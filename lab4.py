import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple


class MNISTDataLoader:
	@staticmethod
	def load_mnist_simple(num_samples: int = 10000) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
		"""Загрузка упрощенной (синтетической) версии MNIST: X_train, y_train, X_test, y_test"""
		np.random.seed(42)
		n_train = int(num_samples * 0.8)
		n_test = num_samples - n_train

		def make_batch(n):
			X = np.random.randn(n, 28, 28, 1) * 0.3
			y = np.random.randint(0, 10, n)
			for i in range(n):
				X[i, 10:18, 10:18, 0] += y[i] * 0.5
			return X, y

		X_train, y_train = make_batch(n_train)
		X_test, y_test = make_batch(n_test)

		# Нормализуем в [0, 1] по общему min/max.
		lo = min(X_train.min(), X_test.min())
		hi = max(X_train.max(), X_test.max())
		X_train = ((X_train - lo) / (hi - lo)).astype(np.float32)
		X_test = ((X_test - lo) / (hi - lo)).astype(np.float32)
		return X_train, y_train, X_test, y_test

	@staticmethod
	def visualize_samples(X: np.ndarray, y: np.ndarray, num_samples: int = 10):
		plt.figure(figsize=(12, 4))
		for i in range(num_samples):
			plt.subplot(2, 5, i + 1)
			plt.imshow(X[i].reshape(28, 28), cmap='gray')
			plt.title(f"Label: {y[i]}")
			plt.axis('off')
		plt.tight_layout()
		plt.show()

	@staticmethod
	def one_hot_encode(y: np.ndarray, num_classes: int = 10) -> np.ndarray:
		return np.eye(num_classes)[y]


class ConvLayer:
	def __init__(self, num_filters: int, filter_size: int, stride: int = 1, padding: str = 'valid', in_channels: int = None):
		"""
		Сверточный слой.
		in_channels - число входных каналов; если None, определяется при первом forward.
		"""
		self.num_filters = num_filters
		self.filter_size = filter_size
		self.stride = stride
		self.padding = padding
		self.in_channels = in_channels
		self.filters = None
		self.biases = np.zeros(num_filters)
		if in_channels is not None:
			self._init_weights(in_channels)
		self.last_input = None
		self.last_cols = None
		self.last_out_shape = None
		self.last_pad = None

	def _init_weights(self, c_in: int):
		self.in_channels = c_in
		limit = np.sqrt(2.0 / (self.filter_size * self.filter_size * c_in))
		self.filters = np.random.randn(self.filter_size, self.filter_size, c_in, self.num_filters) * limit
		self.biases = np.zeros(self.num_filters)

	def _out_and_pad(self, h: int, w: int):
		k, s = self.filter_size, self.stride
		if self.padding == 'same':
			out_h = (h + s - 1) // s
			out_w = (w + s - 1) // s
			ph = max(0, (out_h - 1) * s + k - h)
			pw = max(0, (out_w - 1) * s + k - w)
		else:
			out_h = (h - k) // s + 1
			out_w = (w - k) // s + 1
			ph = pw = 0
		if out_h <= 0 or out_w <= 0:
			raise ValueError(f"Вход {h}x{w} меньше фильтра {k}x{k} при padding='{self.padding}'")
		return out_h, out_w, ph // 2, ph - ph // 2, pw // 2, pw - pw // 2

	def convolve(self, image: np.ndarray, filter_idx: int) -> np.ndarray:
		"""Эталонная (медленная) свертка одного изображения (H, W, C) одним фильтром.
		forward() считает то же самое, но векторно. Оставлено для проверки/демонстрации."""
		if self.filters is None:
			self._init_weights(image.shape[-1])
		h, w, _ = image.shape
		out_h, out_w, pt, pb, pl, pr = self._out_and_pad(h, w)
		xp = np.pad(image, ((pt, pb), (pl, pr), (0, 0)), mode='constant')
		k = self.filter_size
		flt = self.filters[:, :, :, filter_idx]
		out = np.zeros((out_h, out_w))
		for i in range(out_h):
			for j in range(out_w):
				vs, hs = i * self.stride, j * self.stride
				out[i, j] = np.sum(xp[vs:vs + k, hs:hs + k, :] * flt) + self.biases[filter_idx]
		return out

	def forward(self, input_data: np.ndarray) -> np.ndarray:
		"""Прямой проход (im2col + матричное умножение, все каналы входа)."""
		n, h, w, c = input_data.shape
		if self.filters is None or self.filters.shape[2] != c:
			self._init_weights(c)
		out_h, out_w, pt, pb, pl, pr = self._out_and_pad(h, w)
		xp = np.pad(input_data, ((0, 0), (pt, pb), (pl, pr), (0, 0)), mode='constant')
		k, s = self.filter_size, self.stride
		cols = np.empty((n, out_h, out_w, k * k * c), dtype=input_data.dtype)
		idx = 0
		for i in range(k):
			for j in range(k):
				cols[..., idx * c:(idx + 1) * c] = xp[:, i:i + out_h * s:s, j:j + out_w * s:s, :]
				idx += 1
		w_mat = self.filters.reshape(k * k * c, self.num_filters)
		out = cols.reshape(-1, k * k * c) @ w_mat + self.biases
		out = out.reshape(n, out_h, out_w, self.num_filters)
		self.last_input = input_data
		self.last_cols = cols
		self.last_out_shape = (out_h, out_w)
		self.last_pad = (pt, pb, pl, pr)
		return out

	def backward(self, grad_output: np.ndarray, learning_rate: float = 0.01) -> np.ndarray:
		n = grad_output.shape[0]
		out_h, out_w = self.last_out_shape
		k, s, c = self.filter_size, self.stride, self.in_channels
		dout = grad_output.reshape(-1, self.num_filters)
		cols_flat = self.last_cols.reshape(-1, k * k * c)

		grad_filters = (cols_flat.T @ dout).reshape(self.filters.shape)
		grad_biases = dout.sum(axis=0)

		dcols = (dout @ self.filters.reshape(k * k * c, self.num_filters).T).reshape(self.last_cols.shape)
		pt, pb, pl, pr = self.last_pad
		h, w = self.last_input.shape[1:3]
		grad_xp = np.zeros((n, h + pt + pb, w + pl + pr, c))
		idx = 0
		for i in range(k):
			for j in range(k):
				grad_xp[:, i:i + out_h * s:s, j:j + out_w * s:s, :] += dcols[..., idx * c:(idx + 1) * c]
				idx += 1
		grad_input = grad_xp[:, pt:pt + h, pl:pl + w, :]

		self.filters -= learning_rate * grad_filters / n
		self.biases -= learning_rate * grad_biases / n
		return grad_input


class MaxPoolLayer:
	def __init__(self, pool_size: int = 2, stride: int = 2):
		self.pool_size = pool_size
		self.stride = stride
		self.last_input = None
		self.argmax = None
		self.out_shape = None

	def forward(self, input_data: np.ndarray) -> np.ndarray:
		n, h, w, c = input_data.shape
		p, s = self.pool_size, self.stride
		out_h = (h - p) // s + 1
		out_w = (w - p) // s + 1
		windows = np.empty((n, out_h, out_w, c, p * p))
		idx = 0
		for i in range(p):
			for j in range(p):
				windows[..., idx] = input_data[:, i:i + out_h * s:s, j:j + out_w * s:s, :]
				idx += 1
		self.argmax = np.argmax(windows, axis=-1)
		self.last_input = input_data
		self.out_shape = (out_h, out_w)
		return np.max(windows, axis=-1)

	def backward(self, grad_output: np.ndarray) -> np.ndarray:
		p, s = self.pool_size, self.stride
		out_h, out_w = self.out_shape
		grad_input = np.zeros_like(self.last_input)
		idx = 0
		for i in range(p):
			for j in range(p):
				mask = (self.argmax == idx)
				grad_input[:, i:i + out_h * s:s, j:j + out_w * s:s, :] += grad_output * mask
				idx += 1
		return grad_input


class ReLUActivation:
	def __init__(self):
		self.last_input = None

	def forward(self, input_data: np.ndarray) -> np.ndarray:
		self.last_input = input_data
		return np.maximum(0, input_data)

	def backward(self, grad_output: np.ndarray) -> np.ndarray:
		return grad_output * (self.last_input > 0)


class SimpleCNN:
	def __init__(self):
		"""Conv -> ReLU -> Pool -> Conv -> ReLU -> Pool -> Flatten -> FC(128) -> FC(10)"""
		self.conv1 = ConvLayer(num_filters=32, filter_size=3, padding='valid', in_channels=1)
		self.relu1 = ReLUActivation()
		self.pool1 = MaxPoolLayer(pool_size=2, stride=2)
		self.conv2 = ConvLayer(num_filters=64, filter_size=3, padding='valid', in_channels=32)
		self.relu2 = ReLUActivation()
		self.pool2 = MaxPoolLayer(pool_size=2, stride=2)

		self.fc1_weights = np.random.randn(5 * 5 * 64, 128) * np.sqrt(2.0 / (5 * 5 * 64))
		self.fc1_biases = np.zeros(128)
		self.fc2_weights = np.random.randn(128, 10) * np.sqrt(2.0 / 128)
		self.fc2_biases = np.zeros(10)

		self.cache = {}
		self.training_history = []

	def flatten(self, input_data: np.ndarray) -> np.ndarray:
		return input_data.reshape(input_data.shape[0], -1)

	def softmax(self, x: np.ndarray) -> np.ndarray:
		exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
		return exp_x / np.sum(exp_x, axis=1, keepdims=True)

	def forward(self, x: np.ndarray) -> np.ndarray:
		x = self.conv1.forward(x)
		x = self.relu1.forward(x)
		x = self.pool1.forward(x)
		x = self.conv2.forward(x)
		x = self.relu2.forward(x)
		x = self.pool2.forward(x)

		self.cache['pool2_shape'] = x.shape          # нужно для reshape в backward
		flat = self.flatten(x)
		z1 = flat @ self.fc1_weights + self.fc1_biases
		a1 = np.maximum(0, z1)
		z2 = a1 @ self.fc2_weights + self.fc2_biases
		probs = self.softmax(z2)

		self.cache.update(flat=flat, z1=z1, a1=a1, probs=probs)
		return probs

	def backward(self, x: np.ndarray, y: np.ndarray, learning_rate: float = 0.01):
		"""Полный обратный проход: softmax+CE -> FC2 -> ReLU -> FC1 -> Pool2 -> ReLU2 -> Conv2 -> Pool1 -> ReLU1 -> Conv1"""
		n = x.shape[0]
		y_oh = np.eye(10)[y] if y.ndim == 1 else y

		# Градиент softmax + cross-entropy
		dz2 = self.cache['probs'] - y_oh
		grad_fc2_w = self.cache['a1'].T @ dz2
		grad_fc2_b = dz2.sum(axis=0)

		da1 = dz2 @ self.fc2_weights.T
		dz1 = da1 * (self.cache['z1'] > 0)           # ReLU перед FC2
		grad_fc1_w = self.cache['flat'].T @ dz1
		grad_fc1_b = dz1.sum(axis=0)

		d = (dz1 @ self.fc1_weights.T).reshape(self.cache['pool2_shape'])
		d = self.pool2.backward(d)
		d = self.relu2.backward(d)
		d = self.conv2.backward(d, learning_rate)
		d = self.pool1.backward(d)
		d = self.relu1.backward(d)
		self.conv1.backward(d, learning_rate)

		self.fc1_weights -= learning_rate * grad_fc1_w / n
		self.fc1_biases -= learning_rate * grad_fc1_b / n
		self.fc2_weights -= learning_rate * grad_fc2_w / n
		self.fc2_biases -= learning_rate * grad_fc2_b / n

	def predict(self, x: np.ndarray, batch_size: int = 128) -> np.ndarray:
		preds = []
		for i in range(0, len(x), batch_size):
			preds.append(np.argmax(self.forward(x[i:i + batch_size]), axis=1))
		return np.concatenate(preds)

	def accuracy(self, x: np.ndarray, y: np.ndarray) -> float:
		return float(np.mean(self.predict(x) == y))


class SimpleMLP:
	"""Простой MLP 784->128->10 для честного сравнения с CNN (вместо заглушки)."""
	def __init__(self, input_size: int = 784, hidden: int = 128, num_classes: int = 10):
		self.W1 = np.random.randn(input_size, hidden) * np.sqrt(2.0 / input_size)
		self.b1 = np.zeros(hidden)
		self.W2 = np.random.randn(hidden, num_classes) * np.sqrt(2.0 / hidden)
		self.b2 = np.zeros(num_classes)

	def forward(self, x: np.ndarray) -> np.ndarray:
		self.x = x.reshape(len(x), -1)
		self.z1 = self.x @ self.W1 + self.b1
		self.a1 = np.maximum(0, self.z1)
		z2 = self.a1 @ self.W2 + self.b2
		e = np.exp(z2 - z2.max(axis=1, keepdims=True))
		self.probs = e / e.sum(axis=1, keepdims=True)
		return self.probs

	def backward(self, y: np.ndarray, learning_rate: float = 0.01):
		n = len(y)
		dz2 = self.probs - np.eye(self.W2.shape[1])[y]
		gW2, gb2 = self.a1.T @ dz2, dz2.sum(axis=0)
		dz1 = (dz2 @ self.W2.T) * (self.z1 > 0)
		gW1, gb1 = self.x.T @ dz1, dz1.sum(axis=0)
		self.W2 -= learning_rate * gW2 / n
		self.b2 -= learning_rate * gb2 / n
		self.W1 -= learning_rate * gW1 / n
		self.b1 -= learning_rate * gb1 / n

	def predict(self, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
		return np.concatenate([np.argmax(self.forward(x[i:i + batch_size]), axis=1)
							   for i in range(0, len(x), batch_size)])

	def accuracy(self, x: np.ndarray, y: np.ndarray) -> float:
		return float(np.mean(self.predict(x) == y))


class CNNvsMLPComparator:
	def __init__(self):
		self.cnn_history = []
		self.mlp_history = []

	@staticmethod
	def cross_entropy_loss(predictions, targets):
		epsilon = 1e-12
		predictions = np.clip(predictions, epsilon, 1. - epsilon)
		n = predictions.shape[0]
		return -np.sum(np.log(predictions[np.arange(n), targets])) / n

	def train_cnn(self, X_train, y_train, X_test, y_test, epochs=10, batch_size=32, learning_rate=0.01):
		print("Обучение CNN...")
		cnn = SimpleCNN()
		for epoch in range(epochs):
			idx = np.random.permutation(len(X_train))
			Xs, ys = X_train[idx], y_train[idx]
			total_loss, correct = 0.0, 0
			for i in range(0, len(Xs), batch_size):
				bx, by = Xs[i:i + batch_size], ys[i:i + batch_size]
				probs = cnn.forward(bx)
				total_loss += self.cross_entropy_loss(probs, by) * len(bx)
				correct += np.sum(np.argmax(probs, axis=1) == by)
				cnn.backward(bx, by, learning_rate)
			train_acc = correct / len(Xs)
			test_acc = cnn.accuracy(X_test, y_test)
			self.cnn_history.append({'epoch': epoch, 'train_loss': total_loss / len(Xs),
									 'train_accuracy': train_acc, 'test_accuracy': test_acc})
			print(f"Epoch {epoch}: Loss={total_loss / len(Xs):.4f}, "
				  f"Train Acc={train_acc:.2f}, Test Acc={test_acc:.2f}")
		return cnn

	def train_mlp(self, X_train, y_train, X_test, y_test, epochs=10, batch_size=32, learning_rate=0.01):
		print("\nОбучение MLP...")
		mlp = SimpleMLP()
		for epoch in range(epochs):
			idx = np.random.permutation(len(X_train))
			Xs, ys = X_train[idx], y_train[idx]
			total_loss, correct = 0.0, 0
			for i in range(0, len(Xs), batch_size):
				bx, by = Xs[i:i + batch_size], ys[i:i + batch_size]
				probs = mlp.forward(bx)
				total_loss += self.cross_entropy_loss(probs, by) * len(bx)
				correct += np.sum(np.argmax(probs, axis=1) == by)
				mlp.backward(by, learning_rate)
			test_acc = mlp.accuracy(X_test, y_test)
			self.mlp_history.append({'epoch': epoch, 'train_loss': total_loss / len(Xs),
									 'train_accuracy': correct / len(Xs), 'test_accuracy': test_acc})
			print(f"Epoch {epoch}: Loss={total_loss / len(Xs):.4f}, "
				  f"Train Acc={correct / len(Xs):.2f}, Test Acc={test_acc:.2f}")
		return mlp

	def plot_comparison(self):
		if not self.cnn_history:
			print("История обучения пуста - сначала обучите модели.")
			return
		epochs = [h['epoch'] for h in self.cnn_history]
		cnn_acc = [h['test_accuracy'] for h in self.cnn_history]
		plt.figure(figsize=(10, 6))
		plt.plot(epochs, cnn_acc, 'b-', linewidth=2, label='CNN')
		if self.mlp_history:
			mlp_acc = [h['test_accuracy'] for h in self.mlp_history[:len(epochs)]]
			plt.plot(epochs[:len(mlp_acc)], mlp_acc, 'r--', linewidth=2, label='MLP')
		plt.title('Сравнение CNN и MLP на MNIST', fontsize=14)
		plt.xlabel('Эпоха')
		plt.ylabel('Точность на тесте')
		plt.legend()
		plt.grid(True, alpha=0.3)
		plt.show()


def main():
	print("Лабораторная работа 4: Сверточные нейронные сети")
	print("=" * 50)

	print("\n1. Загрузка данных MNIST...")
	loader = MNISTDataLoader()
	X_train, y_train, X_test, y_test = loader.load_mnist_simple(num_samples=5000)
	print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
	print(f"  X_test:  {X_test.shape}, y_test:  {y_test.shape}")

	print("\n2. Визуализация образцов...")
	loader.visualize_samples(X_train[:10], y_train[:10])

	print("\n3. Обучение CNN...")
	comparator = CNNvsMLPComparator()
	cnn_model = comparator.train_cnn(X_train, y_train, X_test, y_test, epochs=5)

	print("\n4. Обучение MLP для сравнения...")
	comparator.train_mlp(X_train, y_train, X_test, y_test, epochs=5)

	print("\n5. Сравнение результатов CNN и MLP...")
	comparator.plot_comparison()

	print("\n6. Анализ архитектуры CNN:")
	n_params = (cnn_model.conv1.filters.size + cnn_model.conv1.biases.size +
				cnn_model.conv2.filters.size + cnn_model.conv2.biases.size +
				cnn_model.fc1_weights.size + cnn_model.fc1_biases.size +
				cnn_model.fc2_weights.size + cnn_model.fc2_biases.size)
	print(f" - Всего обучаемых параметров: {n_params}")
	print(" - Размеры карт признаков: 28x28x1 -> 26x26x32 -> 13x13x32 -> 11x11x64 -> 5x5x64")
	print(" - Пулинг 2x2 уменьшает каждую карту признаков в 2 раза")

	print("\n7. Эксперимент с разными архитектурами CNN:")
	architectures = [
		"Conv(32,3x3) -> Pool -> Conv(64,3x3) -> Pool -> FC(128) -> Output",
		"Conv(16,5x5) -> Pool -> Conv(32,5x5) -> Pool -> FC(64) -> Output",
		"Conv(64,3x3) -> Conv(64,3x3) -> Pool -> Conv(128,3x3) -> FC(256) -> Output",
	]
	for i, arch in enumerate(architectures):
		print(f"\n  Архитектура {i + 1}: {arch}")


if __name__ == "__main__":
	main()