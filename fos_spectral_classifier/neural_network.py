"""A minimal multi-layer perceptron implemented with NumPy / CuPy."""
import numpy as np
from .gpu_utils import get_array_lib, to_cpu, gpu_available


class NeuralNetwork:
    def __init__(self,
                 input_size: int,
                 hidden_sizes,
                 output_size: int,
                 learning_rate: float = 0.01,
                 activation: str = "relu",
                 output_activation: str = "softmax",
                 regularization=None,
                 lambda_reg: float = 0.001,
                 use_gpu: bool = True):
        self.input_size = input_size
        self.hidden_sizes = list(hidden_sizes)
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.activation = activation
        self.output_activation = output_activation
        self.regularization = regularization
        self.lambda_reg = lambda_reg
        self.use_gpu = use_gpu and gpu_available()
        self.xp = get_array_lib() if self.use_gpu else np

        self.weights = []
        self.biases = []
        self.z_list = []
        self.a_list = []
        self._init_parameters()

    def _init_parameters(self):
        xp = self.xp
        sizes = [self.input_size] + self.hidden_sizes + [self.output_size]
        for i in range(len(sizes) - 1):
            scale = np.sqrt(2.0 / sizes[i]) if self.activation == "relu" \
                else np.sqrt(1.0 / sizes[i])
            self.weights.append(xp.random.randn(sizes[i], sizes[i + 1]) * scale)
            self.biases.append(xp.zeros((1, sizes[i + 1])))

    def _activate(self, x):
        if self.activation == "relu":
            return self.xp.maximum(0.0, x)
        return 1.0 / (1.0 + self.xp.exp(-self.xp.clip(x, -250, 250)))

    def _activate_derivative(self, a):
        if self.activation == "relu":
            return (a > 0).astype(a.dtype)
        return a * (1.0 - a)

    def _softmax(self, x):
        z = x - self.xp.max(x, axis=1, keepdims=True)
        e = self.xp.exp(z)
        return e / self.xp.sum(e, axis=1, keepdims=True)

    def _sigmoid(self, x):
        return 1.0 / (1.0 + self.xp.exp(-self.xp.clip(x, -250, 250)))

    def forward(self, X):
        self.z_list, self.a_list = [], []
        a = X
        for W, b in zip(self.weights[:-1], self.biases[:-1]):
            z = a @ W + b
            a = self._activate(z)
            self.z_list.append(z)
            self.a_list.append(a)
        z_out = a @ self.weights[-1] + self.biases[-1]
        self.z_list.append(z_out)
        if self.output_activation == "softmax":
            out = self._softmax(z_out)
        elif self.output_activation == "sigmoid":
            out = self._sigmoid(z_out)
        else:
            out = z_out
        self.a_list.append(out)
        return out

    def compute_loss(self, y_true, y_pred):
        m = y_true.shape[0]
        eps = 1e-12
        if self.output_activation == "softmax":
            loss = -self.xp.sum(y_true * self.xp.log(y_pred + eps)) / m
        elif self.output_activation == "sigmoid":
            loss = -self.xp.mean(y_true * self.xp.log(y_pred + eps)
                                 + (1 - y_true) * self.xp.log(1 - y_pred + eps))
        else:
            loss = self.xp.mean((y_true - y_pred) ** 2)
        if self.regularization == "L1":
            loss += self.lambda_reg * sum(self.xp.sum(self.xp.abs(W)) for W in self.weights)
        elif self.regularization == "L2":
            loss += 0.5 * self.lambda_reg * sum(self.xp.sum(W * W) for W in self.weights)
        return float(loss)

    def backward(self, X, y_true, y_pred):
        m = X.shape[0]
        if self.output_activation in ("softmax", "sigmoid"):
            dz = (y_pred - y_true) / m
        else:
            dz = 2.0 * (y_pred - y_true) / m

        grad_W = [None] * len(self.weights)
        grad_b = [None] * len(self.biases)

        grad_W[-1] = self.a_list[-2].T @ dz
        grad_b[-1] = self.xp.sum(dz, axis=0, keepdims=True)
        da = dz @ self.weights[-1].T

        for i in reversed(range(len(self.weights) - 1)):
            dz = da * self._activate_derivative(self.a_list[i])
            prev = X if i == 0 else self.a_list[i - 1]
            grad_W[i] = prev.T @ dz
            grad_b[i] = self.xp.sum(dz, axis=0, keepdims=True)
            if i > 0:
                da = dz @ self.weights[i].T

        for i, W in enumerate(self.weights):
            if self.regularization == "L1":
                grad_W[i] += self.lambda_reg * self.xp.sign(W)
            elif self.regularization == "L2":
                grad_W[i] += self.lambda_reg * W
            self.weights[i] -= self.learning_rate * grad_W[i]
            self.biases[i] -= self.learning_rate * grad_b[i]

    def predict_proba(self, X):
        if self.use_gpu:
            X = self.xp.asarray(X)
        out = self.forward(X)
        return to_cpu(out) if self.use_gpu else out

    def predict(self, X):
        proba = self.predict_proba(X)
        if proba.shape[1] == 1:
            return (proba.flatten() > 0.5).astype(int)
        return np.argmax(proba, axis=1)

    def accuracy(self, y_true, y_proba):
        y_true_np = np.asarray(to_cpu(y_true))
        y_pred_np = np.asarray(to_cpu(y_proba))
        if y_true_np.ndim > 1 and y_true_np.shape[1] > 1:
            y_true_labels = np.argmax(y_true_np, axis=1)
        else:
            y_true_labels = y_true_np.flatten().astype(int)
        if y_pred_np.ndim > 1 and y_pred_np.shape[1] > 1:
            y_pred_labels = np.argmax(y_pred_np, axis=1)
        else:
            y_pred_labels = (y_pred_np.flatten() > 0.5).astype(int)
        return float(np.mean(y_true_labels == y_pred_labels))

    def get_parameters(self):
        return ([to_cpu(w) for w in self.weights],
                [to_cpu(b) for b in self.biases])

    def set_parameters(self, weights, biases):
        self.weights = [self.xp.asarray(w) for w in weights]
        self.biases = [self.xp.asarray(b) for b in biases]
