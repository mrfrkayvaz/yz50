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

initial_loss = compute_loss(neurons, y_real)

loss_history = [initial_loss]
weight_change = 0.02

for i in range(5):
  weights[2] = [weight - weight_change for weight in weights[2]]

  neurons = [
    forward_pass(inputs, weights[number], biases[number])
    for number in range(neuron_count)
  ]

  new_loss = compute_loss(neurons, y_real)
  loss_history.append(new_loss)

plt.figure(figsize=(8, 4))
plt.plot(loss_history, marker="o", color="purple", linestyle="-")
plt.title("loss graph")
plt.xlabel("step")
plt.ylabel("loss")
plt.grid(True)
plt.show()