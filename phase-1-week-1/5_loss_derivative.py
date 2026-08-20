import random
import math
import matplotlib.pyplot as plt

sigmoid = lambda x: 1 / (1 + math.exp(-x))

def forward_pass(inputs, weights, bias):
  mul = [x * w for x, w in zip(inputs, weights)]

  z = sum(mul) + bias

  return sigmoid(z)

input_count = 6

random.seed(42)
inputs = [random.random() for _ in range(input_count)]

random.seed(None)

neuron_count = 3

weights = [
  [random.random() - 0.5 for _ in range(input_count)]
  for number in range(neuron_count)
]

biases = [random.random() - 0.5 for _ in range(neuron_count)]

def compute_loss(preds, targets):
  errors = [(p - t) ** 2 for p, t in zip(preds, targets)]
  total_loss = sum(errors) / len(targets)
  return total_loss

y_real = [0.6, 0.3, 0.8]

neurons = [
  forward_pass(inputs, weights[number], biases[number])
  for number in range(neuron_count)
]

epochs = 500
learning_rate = 0.1
epsilon = 0.0001
loss_history = []

for epoch in range(epochs):
  neurons = [
    forward_pass(inputs, weights[number], biases[number])
    for number in range(neuron_count)
  ]

  current_loss = compute_loss(neurons, y_real)
  loss_history.append(current_loss)

  for j in range(neuron_count):
    for i in range(input_count):
      weights[j][i] += epsilon

      new_neurons = [
        forward_pass(inputs, weights[number], biases[number])
        for number in range(neuron_count)
      ]
      new_loss = compute_loss(new_neurons, y_real)
      weights[j][i] -= epsilon

      grad = (new_loss - current_loss) / epsilon

      weights[j][i] -= learning_rate * grad

      neurons = [
        forward_pass(inputs, weights[number], biases[number])
        for number in range(neuron_count)
      ]
      current_loss = compute_loss(neurons, y_real)

  for j in range(neuron_count):
    biases[j] += epsilon

    new_neurons = [
      forward_pass(inputs, weights[number], biases[number])
      for number in range(neuron_count)
    ]
    new_loss = compute_loss(new_neurons, y_real)
    biases[j] -= epsilon

    grad = (new_loss - current_loss) / epsilon

    biases[j] -= learning_rate * grad

    neurons = [
      forward_pass(inputs, weights[number], biases[number])
      for number in range(neuron_count)
    ]
    current_loss = compute_loss(neurons, y_real)

plt.figure(figsize=(8, 4))
plt.plot(loss_history, marker="o", color="purple", linestyle="-")
plt.title("loss graph")
plt.xlabel("step")
plt.ylabel("loss")
plt.grid(True)
plt.show()

print(neurons)