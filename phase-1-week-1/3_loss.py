import random
import math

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

neurons = [
  forward_pass(inputs, weights[number], biases[number])
  for number in range(neuron_count)
]

y_real = [0.6, 0.3, 0.8]

def compute_loss(preds, targets):
  errors = [(p - t) ** 2 for p, t in zip(preds, targets)]
  return sum(errors) / len(targets)

loss = compute_loss(neurons, y_real)
print(loss)