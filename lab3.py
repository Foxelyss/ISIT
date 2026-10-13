import numpy as np
import matplotlib.pyplot as plt
from lab2 import LossFunctions, DataGenerator

def get_scalar(value):
	return float(np.asarray(value).flatten()[0])


class NeuralLayer:
	"""Слой нейронной сети"""

	def __init__(self, num_inputs, num_neurons, activation_function="sigmoid"):
		limit = np.sqrt(6 / (num_inputs + num_neurons))
		self.weights = np.random.uniform(-limit, limit, (num_inputs, num_neurons))
		self.biases = np.random.uniform(-0.1, 0.1, num_neurons)
		self.activation_function = activation_function
		self.last_inputs = None
		self.last_output = None
		self.last_weighted_sum = None

	def activate(self, x):
		if self.activation_function == "sigmoid":
			return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))
		elif self.activation_function == "relu":
			return np.maximum(0, x)
		elif self.activation_function == "tanh":
			return np.tanh(x)
		elif self.activation_function == "linear":
			return x
		else:
			raise ValueError(f"Неизвестная функция активации: {self.activation_function}")

	def activate_derivative(self, x):
		if self.activation_function == "sigmoid":
			sig = self.activate(x)
			return sig * (1 - sig)
		elif self.activation_function == "relu":
			return (x > 0).astype(float)
		elif self.activation_function == "tanh":
			return 1 - np.tanh(x) ** 2
		elif self.activation_function == "linear":
			return np.ones_like(x)
		else:
			raise ValueError(f"Неизвестная функция активации: {self.activation_function}")

	def forward(self, inputs):
		self.last_inputs = inputs
		self.last_weighted_sum = np.dot(inputs, self.weights) + self.biases
		self.last_output = self.activate(self.last_weighted_sum)
		return self.last_output


class MultiLayerNetwork:
	"""Многослойная нейронная сеть"""

	def __init__(self, layers_config, learning_rate=0.1):
		self.layers = []
		self.learning_rate = learning_rate

		for i in range(len(layers_config) - 1):
			layer = NeuralLayer(
				layers_config[i],
				layers_config[i + 1],
				activation_function="sigmoid" 
			)
			self.layers.append(layer)

	def forward(self, inputs):
		current_output = inputs
		for layer in self.layers:
			current_output = layer.forward(current_output)
		return current_output

	def backward(self, error):
		"""Обратное распространение ошибки"""
		gradients = []
		next_delta = None

		for i in reversed(range(len(self.layers))):
			layer = self.layers[i]

			if i == len(self.layers) - 1:
				delta = error * layer.activate_derivative(layer.last_weighted_sum)
			else:
				next_layer = self.layers[i + 1]
				delta = np.dot(next_delta, next_layer.weights.T) * layer.activate_derivative(layer.last_weighted_sum)

			if i == 0:
				grad_weights = np.outer(self.layers[0].last_inputs, delta)
			else:
				grad_weights = np.outer(self.layers[i - 1].last_output, delta)

			grad_biases = delta

			gradients.insert(0, (grad_weights, grad_biases))
			next_delta = delta

		return gradients

	def update_weights(self, gradients):
		for i, (grad_weights, grad_biases) in enumerate(gradients):
			self.layers[i].weights -= self.learning_rate * grad_weights
			self.layers[i].biases -= self.learning_rate * grad_biases

	def predict(self, inputs, threshold=0.5):
		outputs = self.forward(inputs)
		return (outputs > threshold).astype(int)


class NetworkTrainer:
	"""Класс для обучения многослойной сети"""

	def __init__(self, network, loss_function="mse"):
		self.network = network
		self.loss_function = loss_function
		self.training_history = []

	def train(self, training_data, epochs=1000, verbose=True, validation_data=None):
		for epoch in range(epochs):
			total_loss = 0
			correct_predictions = 0

			for inputs, target in training_data:
				prediction = self.network.forward(inputs)
				target_val = get_scalar(target)
				target_int = int(target_val)
				
				error = prediction - target_val

				pred_flat = np.atleast_1d(prediction).flatten()
				target_flat = np.atleast_1d(target_val)

				if self.loss_function == "mse":
					loss = LossFunctions.mse_loss(pred_flat, target_flat)
				else:
					loss = LossFunctions.binary_cross_entropy(pred_flat, target_flat)
				
				total_loss += float(np.mean(loss))
				gradients = self.network.backward(error)
				self.network.update_weights(gradients)
				predicted_class = 1 if get_scalar(prediction) > 0.5 else 0

				if predicted_class == target_int:
					correct_predictions += 1

			val_accuracy = 0
			if validation_data:
				val_correct = 0
				for val_inputs, val_target in validation_data:
					val_prediction = self.network.forward(val_inputs)
					val_predicted_class = 1 if get_scalar(val_prediction) > 0.5 else 0
					val_target_int = int(get_scalar(val_target))
					if val_predicted_class == val_target_int:
						val_correct += 1
				val_accuracy = val_correct / len(validation_data)

			accuracy = correct_predictions / len(training_data)
			epoch_history = {
				"epoch": epoch,
				"loss": total_loss / len(training_data),
				"accuracy": accuracy,
				"val_accuracy": val_accuracy if validation_data else None,
			}
			self.training_history.append(epoch_history)

			if verbose and epoch % 100 == 0:
				val_info = f", Val Accuracy = {val_accuracy:.2f}" if validation_data else ""
				avg_loss = total_loss / len(training_data)
				print(f"Эпоха {epoch}: Loss = {avg_loss:.4f}, Train Accuracy = {accuracy:.2f}{val_info}")

	def plot_training_progress(self):
		epochs = [h["epoch"] for h in self.training_history]
		losses = [h["loss"] for h in self.training_history]
		train_accuracies = [h["accuracy"] for h in self.training_history]

		fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

		ax1.plot(epochs, losses, "b-", linewidth=2)
		ax1.set_title("Функция потерь во время обучения")
		ax1.set_xlabel("Эпоха")
		ax1.set_ylabel("Loss")
		ax1.grid(True, alpha=0.3)

		ax2.plot(epochs, train_accuracies, "g-", linewidth=2, label="Train Accuracy")

		if self.training_history[0]["val_accuracy"] is not None:
			val_accuracies = [h["val_accuracy"] for h in self.training_history]
			ax2.plot(epochs, val_accuracies, "r--", linewidth=2, label="Val Accuracy")

		ax2.set_title("Точность во время обучения")
		ax2.set_xlabel("Эпоха")
		ax2.set_ylabel("Accuracy")
		ax2.grid(True, alpha=0.3)
		ax2.set_ylim(0, 1.1)
		ax2.legend()

		plt.tight_layout()
		plt.show()


class DecisionBoundaryVisualizer:
	"""Класс для визуализации границ принятия решений"""

	@staticmethod
	def plot_decision_boundary(network, data, title="Граница принятия решения"):
		x_min, x_max = -0.5, 1.5
		y_min, y_max = -0.5, 1.5
		xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01), np.arange(y_min, y_max, 0.01))

		grid_points = np.c_[xx.ravel(), yy.ravel()]
		
		predictions = network.forward(grid_points)
		Z = predictions.flatten().reshape(xx.shape)

		plt.figure(figsize=(10, 8))
		plt.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.RdBu, levels=50)
		plt.colorbar(label="Вероятность класса 1")

		colors = ["blue" if target == 0 else "red" for _, target in data]
		points = np.array([inputs for inputs, _ in data])

		plt.scatter(points[:, 0], points[:, 1], c=colors, s=100, edgecolors="black", alpha=0.8)
		plt.xlabel("Признак 1")
		plt.ylabel("Признак 2")
		plt.title(title)
		plt.grid(True, alpha=0.3)
		plt.show()

	@staticmethod
	def compare_architectures(architectures, data):
		fig, axes = plt.subplots(2, 2, figsize=(15, 12))
		axes = axes.flatten()

		for idx, arch in enumerate(architectures):
			if idx >= len(axes):
				break

			ax = axes[idx]

			network = MultiLayerNetwork(arch, learning_rate=0.5)
			trainer = NetworkTrainer(network)
			trainer.train(data, epochs=2000, verbose=False)

			x_min, x_max = -0.5, 1.5
			y_min, y_max = -0.5, 1.5
			xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01), np.arange(y_min, y_max, 0.01))

			grid_points = np.c_[xx.ravel(), yy.ravel()]

			predictions = network.forward(grid_points)
			Z = predictions.flatten().reshape(xx.shape)
			
			ax.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.RdBu, levels=50)

			colors = ["blue" if target == 0 else "red" for _, target in data]
			points = np.array([inputs for inputs, _ in data])

			ax.scatter(points[:, 0], points[:, 1], c=colors, s=80, edgecolors="black")

			acc = trainer.training_history[-1]['accuracy']
			ax.set_title(f"Архитектура: {arch}\nТочность: {acc:.2f}")
			ax.set_xlabel("Признак 1")
			ax.set_ylabel("Признак 2")
			ax.grid(True, alpha=0.3)

		plt.tight_layout()
		plt.show()


def experiment_xor_solution():
	xor_data = DataGenerator.generate_xor_data()

	architectures = [
		[2, 1],
		[2, 2, 1],
		[2, 4, 1],
		[2, 8, 4, 1],
		[2, 16, 8, 4, 1],
	]

	results = {}

	print("Эксперимент: Решение задачи XOR разными архитектурами")
	print("=" * 60)

	for arch in architectures:
		print(f"\nАрхитектура: {arch}")
		print("-" * 30)

		network = MultiLayerNetwork(arch, learning_rate=0.5)
		trainer = NetworkTrainer(network)
		trainer.train(xor_data, epochs=3000, verbose=False)

		correct = 0
		for inputs, target in xor_data:
			prediction = network.forward(inputs)
			predicted_class = 1 if get_scalar(prediction) > 0.5 else 0
			target_int = int(get_scalar(target))
			if predicted_class == target_int:
				correct += 1

		accuracy = correct / len(xor_data)
		final_loss = trainer.training_history[-1]["loss"]

		print(f"Точность: {accuracy:.2f}")
		print(f"Финальный loss: {final_loss:.4f}")
		print(f"Количество эпох до сходимости: {len(trainer.training_history)}")

		results[str(arch)] = {
			"accuracy": accuracy,
			"final_loss": final_loss,
			"epochs_to_converge": len(trainer.training_history),
			"training_history": trainer.training_history,
		}

		if len(arch) > 2:
			DecisionBoundaryVisualizer.plot_decision_boundary(
				network, xor_data, title=f"Граница решений (Архитектура: {arch})"
			)

	return results


def analyze_network_behavior():
	xor_data = DataGenerator.generate_xor_data()
	learning_rates = [0.01, 0.1, 0.5, 1.0]

	plt.figure(figsize=(12, 8))

	for lr in learning_rates:
		network = MultiLayerNetwork([2, 4, 1], learning_rate=lr)
		trainer = NetworkTrainer(network)
		trainer.train(xor_data, epochs=2000, verbose=False)

		losses = [h["loss"] for h in trainer.training_history]
		plt.plot(losses, label=f"LR = {lr}")

	plt.title("Влияние learning rate на сходимость")
	plt.xlabel("Эпоха")
	plt.ylabel("Loss")
	plt.legend()
	plt.grid(True, alpha=0.3)
	plt.yscale("log")
	plt.show()


def main():
	print("Лабораторная работа 3: Многослойная нейронная сеть")
	print("=" * 50)

	print("\n1. Решение задачи XOR")
	xor_data = DataGenerator.generate_xor_data()
	print("Данные XOR:")
	for inputs, target in xor_data:
		print(f"{inputs} -> {target}")

	print("\n2. Сравнение различных архитектур сетей")
	results = experiment_xor_solution()

	print("\n3. Анализ влияния скорости обучения")
	analyze_network_behavior()

	print("\n4. Сравнение границ принятия решений")
	architectures_to_compare = [[2, 2, 1], [2, 4, 1], [2, 8, 4, 1]]
	DecisionBoundaryVisualizer.compare_architectures(architectures_to_compare, xor_data)

	print("\n5. Итоговый отчет:")
	print("=" * 40)
	for arch, result in results.items():
		print(f"Архитектура {arch}")
		print(f" Точность: {result['accuracy']:.2f}")
		print(f" Финальный loss: {result['final_loss']:.4f}")
		print(f" Эпох до сходимости: {result['epochs_to_converge']}")


if __name__ == "__main__":
	main()