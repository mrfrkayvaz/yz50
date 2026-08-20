import random
import math

input_count = 6

random.seed(42)
inputs = [random.random() for _ in range(input_count)]

random.seed(None)
weights = [random.random() - 0.5 for _ in range(input_count)]

sigmoid = lambda x: 1 / (1 + math.exp(-x))

bias = 0.3

mul = [x * w for x, w in zip(inputs, weights)]

z = sum(mul) + bias

a_1 = sigmoid(z)

print(a_1)