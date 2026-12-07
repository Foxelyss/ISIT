import time
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple


class MNISTDataLoader:
	@staticmethod
	def load_mnist_simple(num_samples=10000):
		np.random.seed(42)
		n_train = int(num_samples * 0.8); n_test = num_samples - n_train

		def make_batch(n):
			X = np.random.randn(n, 28, 28, 1) * 0.3
			y = np.random.randint(0, 10, n)
			for i in range(n):
				X[i, 10:18, 10:18, 0] += y[i] * 0.5
			return X, y

		X_train, y_train = make_batch(n_train); X_test, y_test = make_batch(n_test)
		lo = min(X_train.min(), X_test.min()); hi = max(X_train.max(), X_test.max())
		X_train = ((X_train - lo) / (hi - lo)).astype(np.float32)
		X_test = ((X_test - lo) / (hi - lo)).astype(np.float32)
		return X_train, y_train, X_test, y_test

	@staticmethod
	def visualize_samples(X, y, num_samples=10):
		plt.figure(figsize=(12, 4))
		for i in range(num_samples):
			plt.subplot(2, 5, i + 1); plt.imshow(X[i].reshape(28, 28), cmap='gray')
			plt.title(f"Label: {y[i]}"); plt.axis('off')
		plt.tight_layout(); plt.show()

	@staticmethod
	def one_hot_encode(y, num_classes=10):
		return np.eye(num_classes)[y]


class ConvLayer:
	def __init__(self, num_filters, filter_size, stride=1, padding='valid', in_channels=None):
		self.num_filters = num_filters; self.filter_size = filter_size
		self.stride = stride; self.padding = padding; self.in_channels = in_channels
		self.filters = None; self.biases = np.zeros(num_filters)
		if in_channels is not None: self._init_weights(in_channels)
		self.last_input = None; self.last_cols = None; self.last_out_shape = None; self.last_pad = None

	def _init_weights(self, c_in):
		self.in_channels = c_in
		limit = np.sqrt(2.0 / (self.filter_size * self.filter_size * c_in))
		self.filters = np.random.randn(self.filter_size, self.filter_size, c_in, self.num_filters) * limit
		self.biases = np.zeros(self.num_filters)

	def _out_and_pad(self, h, w):
		k, s = self.filter_size, self.stride
		if self.padding == 'same':
			out_h = (h + s - 1) // s; out_w = (w + s - 1) // s
			ph = max(0, (out_h - 1) * s + k - h); pw = max(0, (out_w - 1) * s + k - w)
		else:
			out_h = (h - k) // s + 1; out_w = (w - k) // s + 1; ph = pw = 0
		if out_h <= 0 or out_w <= 0: raise ValueError("Вход меньше фильтра")
		return out_h, out_w, ph // 2, ph - ph // 2, pw // 2, pw - pw // 2

	def convolve(self, image, filter_idx):
		"""Эталонная (медленная) свертка одного изображения одним фильтром — для демонстрации."""
		if self.filters is None: self._init_weights(image.shape[-1])
		h, w, _ = image.shape
		out_h, out_w, pt, pb, pl, pr = self._out_and_pad(h, w)
		xp = np.pad(image, ((pt, pb), (pl, pr), (0, 0)), mode='constant')
		k = self.filter_size; flt = self.filters[:, :, :, filter_idx]
		out = np.zeros((out_h, out_w))
		for i in range(out_h):
			for j in range(out_w):
				vs, hs = i * self.stride, j * self.stride
				out[i, j] = np.sum(xp[vs:vs + k, hs:hs + k, :] * flt) + self.biases[filter_idx]
		return out

	def forward(self, input_data):
		n, h, w, c = input_data.shape
		if self.filters is None or self.filters.shape[2] != c: self._init_weights(c)
		out_h, out_w, pt, pb, pl, pr = self._out_and_pad(h, w)
		xp = np.pad(input_data, ((0, 0), (pt, pb), (pl, pr), (0, 0)), mode='constant')
		k, s = self.filter_size, self.stride
		cols = np.empty((n, out_h, out_w, k * k * c), dtype=input_data.dtype)
		idx = 0
		for i in range(k):
			for j in range(k):
				cols[..., idx * c:(idx + 1) * c] = xp[:, i:i + out_h * s:s, j:j + out_w * s:s, :]; idx += 1
		w_mat = self.filters.reshape(k * k * c, self.num_filters)
		out = (cols.reshape(-1, k * k * c) @ w_mat + self.biases).reshape(n, out_h, out_w, self.num_filters)
		self.last_input = input_data; self.last_cols = cols
		self.last_out_shape = (out_h, out_w); self.last_pad = (pt, pb, pl, pr)
		return out

	def backward(self, grad_output, learning_rate=0.01):
		n = grad_output.shape[0]; out_h, out_w = self.last_out_shape
		k, s, c = self.filter_size, self.stride, self.in_channels
		dout = grad_output.reshape(-1, self.num_filters)
		cols_flat = self.last_cols.reshape(-1, k * k * c)
		grad_filters = (cols_flat.T @ dout).reshape(self.filters.shape)
		grad_biases = dout.sum(axis=0)
		dcols = (dout @ self.filters.reshape(k * k * c, self.num_filters).T).reshape(self.last_cols.shape)
		pt, pb, pl, pr = self.last_pad; h, w = self.last_input.shape[1:3]
		grad_xp = np.zeros((n, h + pt + pb, w + pl + pr, c)); idx = 0
		for i in range(k):
			for j in range(k):
				grad_xp[:, i:i + out_h * s:s, j:j + out_w * s:s, :] += dcols[..., idx * c:(idx + 1) * c]; idx += 1
		grad_input = grad_xp[:, pt:pt + h, pl:pl + w, :]
		self.filters -= learning_rate * grad_filters / n
		self.biases -= learning_rate * grad_biases / n
		return grad_input


class MaxPoolLayer:
	def __init__(self, pool_size=2, stride=2):
		self.pool_size = pool_size; self.stride = stride
		self.last_input = None; self.argmax = None; self.out_shape = None

	def forward(self, input_data):
		n, h, w, c = input_data.shape; p, s = self.pool_size, self.stride
		out_h = (h - p) // s + 1; out_w = (w - p) // s + 1
		windows = np.empty((n, out_h, out_w, c, p * p)); idx = 0
		for i in range(p):
			for j in range(p):
				windows[..., idx] = input_data[:, i:i + out_h * s:s, j:j + out_w * s:s, :]; idx += 1
		self.argmax = np.argmax(windows, axis=-1)
		self.last_input = input_data; self.out_shape = (out_h, out_w)
		return np.max(windows, axis=-1)

	def backward(self, grad_output):
		p, s = self.pool_size, self.stride; out_h, out_w = self.out_shape
		grad_input = np.zeros_like(self.last_input); idx = 0
		for i in range(p):
			for j in range(p):
				grad_input[:, i:i + out_h * s:s, j:j + out_w * s:s, :] += grad_output * (self.argmax == idx); idx += 1
		return grad_input


class ReLUActivation:
	def __init__(self): self.last_input = None
	def forward(self, x): self.last_input = x; return np.maximum(0, x)
	def backward(self, g): return g * (self.last_input > 0)


def _cnn_flat_size(padding, k1, k2, c_out):
	"""Размер flatten для входа 28x28: conv(k1) -> pool2 -> conv(k2) -> pool2."""
	s = 28
	for k in (k1, k2):
		s = s if padding == 'same' else s - k + 1
		s = (s - 2) // 2 + 1
	return s * s * c_out


def count_params(model):
	if isinstance(model, SimpleMLP):
		return model.W1.size + model.b1.size + model.W2.size + model.b2.size
	return (model.conv1.filters.size + model.conv1.biases.size +
			model.conv2.filters.size + model.conv2.biases.size +
			model.fc1_weights.size + model.fc1_biases.size +
			model.fc2_weights.size + model.fc2_biases.size)


class SimpleCNN:
	def __init__(self, padding='same'):
		"""padding='same' -> размеры как в методичке: 28 -> 28 -> 14 -> 14 -> 7."""
		self.padding = padding
		self.conv1 = ConvLayer(32, 3, padding=padding, in_channels=1)
		self.relu1 = ReLUActivation(); self.pool1 = MaxPoolLayer(2, 2)
		self.conv2 = ConvLayer(64, 3, padding=padding, in_channels=32)
		self.relu2 = ReLUActivation(); self.pool2 = MaxPoolLayer(2, 2)
		flat = _cnn_flat_size(padding, 3, 3, 64)   # 'same': 3136, 'valid': 1600
		self.fc1_weights = np.random.randn(flat, 128) * np.sqrt(2.0 / flat); self.fc1_biases = np.zeros(128)
		self.fc2_weights = np.random.randn(128, 10) * np.sqrt(2.0 / 128); self.fc2_biases = np.zeros(10)
		self.cache = {}; self.layer_shapes = []; self.training_history = []

	def flatten(self, x): return x.reshape(x.shape[0], -1)

	def softmax(self, x):
		e = np.exp(x - np.max(x, axis=1, keepdims=True)); return e / np.sum(e, axis=1, keepdims=True)

	def forward(self, x):
		self.layer_shapes = []   # размеры входа/выхода каждого слоя — для таблицы

		def step(name, layer, t):
			in_shape = t.shape[1:]; t = layer.forward(t)
			self.layer_shapes.append((name, in_shape, t.shape[1:])); return t

		x = step('Conv1', self.conv1, x); x = step('ReLU1', self.relu1, x); x = step('Pool1', self.pool1, x)
		x = step('Conv2', self.conv2, x); x = step('ReLU2', self.relu2, x); x = step('Pool2', self.pool2, x)
		self.cache['pool2_shape'] = x.shape
		flat = self.flatten(x)
		z1 = flat @ self.fc1_weights + self.fc1_biases; a1 = np.maximum(0, z1)
		z2 = a1 @ self.fc2_weights + self.fc2_biases; probs = self.softmax(z2)
		self.cache.update(flat=flat, z1=z1, a1=a1, probs=probs)
		self.layer_shapes.append(('FC1', x.shape[1:], (self.fc1_biases.size,)))
		self.layer_shapes.append(('FC2', (self.fc1_biases.size,), (self.fc2_biases.size,)))
		return probs

	def backward(self, x, y, learning_rate=0.01):
		n = x.shape[0]; y_oh = np.eye(10)[y] if y.ndim == 1 else y
		dz2 = self.cache['probs'] - y_oh
		gf2w, gf2b = self.cache['a1'].T @ dz2, dz2.sum(axis=0)
		dz1 = (dz2 @ self.fc2_weights.T) * (self.cache['z1'] > 0)
		gf1w, gf1b = self.cache['flat'].T @ dz1, dz1.sum(axis=0)
		d = (dz1 @ self.fc1_weights.T).reshape(self.cache['pool2_shape'])
		d = self.pool2.backward(d); d = self.relu2.backward(d); d = self.conv2.backward(d, learning_rate)
		d = self.pool1.backward(d); d = self.relu1.backward(d); self.conv1.backward(d, learning_rate)
		self.fc1_weights -= learning_rate * gf1w / n; self.fc1_biases -= learning_rate * gf1b / n
		self.fc2_weights -= learning_rate * gf2w / n; self.fc2_biases -= learning_rate * gf2b / n

	def predict(self, x, batch_size=128):
		return np.concatenate([np.argmax(self.forward(x[i:i + batch_size]), axis=1) for i in range(0, len(x), batch_size)])

	def accuracy(self, x, y): return float(np.mean(self.predict(x) == y))

	def layer_params(self):
		return {'Conv1': self.conv1.filters.size + self.conv1.biases.size, 'ReLU1': 0, 'Pool1': 0,
				'Conv2': self.conv2.filters.size + self.conv2.biases.size, 'ReLU2': 0, 'Pool2': 0,
				'FC1': self.fc1_weights.size + self.fc1_biases.size,
				'FC2': self.fc2_weights.size + self.fc2_biases.size}


class SmallCNN(SimpleCNN):
	"""Архитектура 2: Conv(16,5x5) -> Pool -> Conv(32,5x5) -> Pool -> FC(64) -> FC(10)."""
	def __init__(self, padding='same'):
		self.padding = padding
		self.conv1 = ConvLayer(16, 5, padding=padding, in_channels=1)
		self.relu1 = ReLUActivation(); self.pool1 = MaxPoolLayer(2, 2)
		self.conv2 = ConvLayer(32, 5, padding=padding, in_channels=16)
		self.relu2 = ReLUActivation(); self.pool2 = MaxPoolLayer(2, 2)
		flat = _cnn_flat_size(padding, 5, 5, 32)   # 'same': 7*7*32=1568
		self.fc1_weights = np.random.randn(flat, 64) * np.sqrt(2.0 / flat); self.fc1_biases = np.zeros(64)
		self.fc2_weights = np.random.randn(64, 10) * np.sqrt(2.0 / 64); self.fc2_biases = np.zeros(10)
		self.cache = {}; self.layer_shapes = []; self.training_history = []


class SimpleMLP:
	"""MLP 784->128->10 для сравнения с CNN."""
	def __init__(self, input_size=784, hidden=128, num_classes=10):
		self.W1 = np.random.randn(input_size, hidden) * np.sqrt(2.0 / input_size); self.b1 = np.zeros(hidden)
		self.W2 = np.random.randn(hidden, num_classes) * np.sqrt(2.0 / hidden); self.b2 = np.zeros(num_classes)
		self.training_history = []

	def forward(self, x):
		self.x = x.reshape(len(x), -1)
		self.z1 = self.x @ self.W1 + self.b1; self.a1 = np.maximum(0, self.z1)
		z2 = self.a1 @ self.W2 + self.b2
		e = np.exp(z2 - z2.max(axis=1, keepdims=True)); self.probs = e / e.sum(axis=1, keepdims=True)
		return self.probs

	def backward(self, x, y, learning_rate=0.01):
		n = len(y); dz2 = self.probs - np.eye(self.W2.shape[1])[y]
		gW2, gb2 = self.a1.T @ dz2, dz2.sum(axis=0)
		dz1 = (dz2 @ self.W2.T) * (self.z1 > 0)
		gW1, gb1 = self.x.T @ dz1, dz1.sum(axis=0)
		self.W2 -= learning_rate * gW2 / n; self.b2 -= learning_rate * gb2 / n
		self.W1 -= learning_rate * gW1 / n; self.b1 -= learning_rate * gb1 / n

	def predict(self, x, batch_size=256):
		return np.concatenate([np.argmax(self.forward(x[i:i + batch_size]), axis=1) for i in range(0, len(x), batch_size)])

	def accuracy(self, x, y): return float(np.mean(self.predict(x) == y))


class CNNvsMLPComparator:
	"""Обучение моделей и вывод данных в формате таблиц из методички."""
	def __init__(self):
		self.cnn_history = []; self.mlp_history = []; self.small_cnn_history = []
		self.results = []; self.models = {}

	@staticmethod
	def cross_entropy_loss(predictions, targets):
		epsilon = 1e-12
		predictions = np.clip(predictions, epsilon, 1. - epsilon)
		n = predictions.shape[0]
		return -np.sum(np.log(predictions[np.arange(n), targets])) / n

	def _train_model(self, model, name, X_train, y_train, X_test, y_test, epochs=5, batch_size=32, learning_rate=0.05):
		print(f"\nОбучение {name}...")
		history = []; train_time = 0.0
		for epoch in range(epochs):
			idx = np.random.permutation(len(X_train)); Xs, ys = X_train[idx], y_train[idx]
			total_loss, correct = 0.0, 0
			t0 = time.perf_counter()
			for i in range(0, len(Xs), batch_size):
				bx, by = Xs[i:i + batch_size], ys[i:i + batch_size]
				probs = model.forward(bx)
				total_loss += self.cross_entropy_loss(probs, by) * len(bx)
				correct += np.sum(np.argmax(probs, axis=1) == by)
				model.backward(bx, by, learning_rate)
			train_time += time.perf_counter() - t0   # чистое время обучения, без оценки на тесте
			train_acc = correct / len(Xs); test_acc = model.accuracy(X_test, y_test)
			history.append({'epoch': epoch, 'train_loss': total_loss / len(Xs),
							'train_accuracy': train_acc, 'test_accuracy': test_acc})
			print(f"Epoch {epoch}: Loss={total_loss / len(Xs):.4f}, Train Acc={train_acc:.3f}, Test Acc={test_acc:.3f}")
		self.results.append({'name': name, 'train_accuracy': history[-1]['train_accuracy'],
							 'test_accuracy': history[-1]['test_accuracy'], 'time': train_time, 'params': count_params(model)})
		self.models[name] = model; model.training_history = history
		return model, history, train_time

	def train_cnn(self, Xtr, ytr, Xte, yte, epochs=5, batch_size=32, learning_rate=0.05):
		m, h, _ = self._train_model(SimpleCNN(), "CNN (32-64)", Xtr, ytr, Xte, yte, epochs, batch_size, learning_rate)
		self.cnn_history = h; return m

	def train_mlp(self, Xtr, ytr, Xte, yte, epochs=5, batch_size=32, learning_rate=0.05):
		m, h, _ = self._train_model(SimpleMLP(), "MLP", Xtr, ytr, Xte, yte, epochs, batch_size, learning_rate)
		self.mlp_history = h; return m

	def train_small_cnn(self, Xtr, ytr, Xte, yte, epochs=5, batch_size=32, learning_rate=0.05):
		m, h, _ = self._train_model(SmallCNN(), "CNN (16-32)", Xtr, ytr, Xte, yte, epochs, batch_size, learning_rate)
		self.small_cnn_history = h; return m

	# ---------- вывод в формате таблиц ----------
	@staticmethod
	def _print_table(headers, rows):
		cols = list(zip(*([headers] + rows)))
		widths = [max(len(str(c)) for c in col) for col in cols]
		sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
		def line(cells): return "| " + " | ".join(str(c).ljust(w) for c, w in zip(cells, widths)) + " |"
		print(sep); print(line(headers)); print(sep)
		for r in rows: print(line(r))
		print(sep)

	def print_results_table(self):
		print("\nТаблица для записи результатов:")
		rows = [[r['name'], f"{r['train_accuracy']:.3f}", f"{r['test_accuracy']:.3f}",
				 f"{r['time']:.1f}", str(r['params'])] for r in self.results]
		self._print_table(["Архитектура", "Точность на трейне", "Точность на тесте",
						   "Время обучения, с", "Количество параметров"], rows)

	@staticmethod
	def _layer_rows(model):
		model.forward(np.zeros((1, 28, 28, 1), dtype=np.float32))   # заполнить layer_shapes
		params = model.layer_params(); shapes = {n: (i, o) for n, i, o in model.layer_shapes}
		fmt = lambda s: "x".join(map(str, s)); rows = []
		for name in ['Conv1', 'Pool1', 'Conv2', 'Pool2', 'FC1', 'FC2']:
			i, o = shapes[name]
			in_str = f"{fmt(i)} = {int(np.prod(i))}" if name == 'FC1' else fmt(i)
			rows.append([name, in_str, fmt(o), str(params[name])])
		rows.append(["Итого", "", "", str(sum(params.values()))]); return rows

	def print_layer_table(self, model, title="Сравнение слоев CNN"):
		print(f"\n{title}:")
		self._print_table(["Слой", "Размер входа", "Размер выхода", "Количество параметров"], self._layer_rows(model))

	def save_tables_csv(self, results_path="results.csv", layers_path="layers.csv"):
		dec = lambda x, n=3: f"{x:.{n}f}".replace('.', ',')
		with open(results_path, 'w', encoding='utf-8-sig') as f:
			f.write("Архитектура;Точность на трейне;Точность на тесте;Время обучения, с;Количество параметров\n")
			for r in self.results:
				f.write(f"{r['name']};{dec(r['train_accuracy'])};{dec(r['test_accuracy'])};{dec(r['time'], 1)};{r['params']}\n")
		model = self.models.get("CNN (32-64)")
		if model is not None:
			with open(layers_path, 'w', encoding='utf-8-sig') as f:
				f.write("Слой;Размер входа;Размер выхода;Количество параметров\n")
				for row in self._layer_rows(model): f.write(";".join(row) + "\n")
		print(f"\nТаблицы сохранены: {results_path}, {layers_path}")

	def plot_comparison(self):
		if not self.cnn_history: print("История обучения пуста."); return
		epochs = [h['epoch'] for h in self.cnn_history]
		plt.figure(figsize=(10, 6))
		plt.plot(epochs, [h['test_accuracy'] for h in self.cnn_history], 'b-', lw=2, label='CNN (32-64)')
		if self.mlp_history:
			plt.plot(epochs[:len(self.mlp_history)], [h['test_accuracy'] for h in self.mlp_history], 'r--', lw=2, label='MLP')
		if self.small_cnn_history:
			plt.plot(epochs[:len(self.small_cnn_history)], [h['test_accuracy'] for h in self.small_cnn_history], 'g-.', lw=2, label='CNN (16-32)')
		plt.title('Сравнение CNN и MLP на MNIST'); plt.xlabel('Эпоха'); plt.ylabel('Точность на тесте')
		plt.legend(); plt.grid(True, alpha=0.3); plt.show()


def main():
	print("1. Загрузка данных MNIST...")
	loader = MNISTDataLoader()
	X_train, y_train, X_test, y_test = loader.load_mnist_simple(num_samples=5000)
	print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
	print(f"  X_test:  {X_test.shape}, y_test:  {y_test.shape}")

	print("\n2. Визуализация образцов..."); loader.visualize_samples(X_train[:10], y_train[:10])

	comparator = CNNvsMLPComparator()
	print("\n3. Обучение CNN (32-64)..."); cnn_model = comparator.train_cnn(X_train, y_train, X_test, y_test, epochs=5)
	print("\n4. Обучение MLP для сравнения..."); comparator.train_mlp(X_train, y_train, X_test, y_test, epochs=5)
	print("\n5. Обучение CNN (16-32)..."); small_model = comparator.train_small_cnn(X_train, y_train, X_test, y_test, epochs=5)

	print("\n6. Данные для таблиц отчета:")
	comparator.print_results_table()
	comparator.print_layer_table(cnn_model, "Сравнение слоев CNN (32-64)")
	comparator.print_layer_table(small_model, "Сравнение слоев CNN (16-32)")
	comparator.save_tables_csv()

	print("\n7. График сравнения..."); comparator.plot_comparison()


if __name__ == "__main__":
	main()