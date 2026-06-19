import numpy as np


class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):

        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))

        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros((1, output_size))

    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return (x > 0).astype(float)

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def forward(self, X):

        self.z1 = X @ self.W1 + self.b1
        self.a1 = self.relu(self.z1)

        self.z2 = self.a1 @ self.W2 + self.b2
        self.output = self.sigmoid(self.z2)

        return self.output

    def backward(self, X, y, lr=0.01):

        m = len(X)

        d_output = (self.output - y)

        dW2 = self.a1.T @ d_output / m
        db2 = np.sum(d_output, axis=0, keepdims=True) / m

        d_hidden = (d_output @ self.W2.T) * self.relu_derivative(self.z1)

        dW1 = X.T @ d_hidden / m
        db1 = np.sum(d_hidden, axis=0, keepdims=True) / m

        self.W2 -= lr * dW2
        self.b2 -= lr * db2

        self.W1 -= lr * dW1
        self.b1 -= lr * db1