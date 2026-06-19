import numpy as np
from nn import NeuralNetwork

X = np.array([
    [0,0],
    [0,1],
    [1,0],
    [1,1]
])

y = np.array([
    [0],
    [1],
    [1],
    [0]
])

nn = NeuralNetwork(
    input_size=2,
    hidden_size=4,
    output_size=1
)

for epoch in range(5000):

    pred = nn.forward(X)

    loss = np.mean((pred - y) ** 2)

    nn.backward(X, y, lr=0.1)

    if epoch % 500 == 0:
        print(f"Epoch {epoch}, Loss = {loss:.6f}")

print("\nРезультат:")

print(nn.forward(X))