import math
import random

nodes = []

class Value:
    def __init__(self, data, parents=()):
        self.data = data
        self.grad = 0
        self.parents = parents
        nodes.append(self)


def add(a, b):
    return Value(a.data + b.data, [(a, 1), (b, 1)])


def mul(a, b):
    return Value(a.data * b.data, [(a, b.data), (b, a.data)])


def sigmoid(a):
    p = 1 / (1 + math.exp(-a.data))
    return Value(p, [(a, p * (1 - p))])


def backward(loss):
    loss.grad = 1

    for v in reversed(nodes):
        for parent, derivative in v.parents:
            parent.grad += v.grad * derivative


def make_layer(n_in, n_out):
    weights = []
    biases = []

    for j in range(n_out):
        row = []
        for i in range(n_in):
            row.append(Value(random.uniform(-1, 1)))

        weights.append(row)
        biases.append(Value(random.uniform(-1, 1)))

    return weights, biases


def layer(x, w, b):
    result = []

    for j in range(len(b)):
        z = b[j]

        for i in range(len(x)):
            z = add(z, mul(x[i], w[j][i]))

        result.append(sigmoid(z))

    return result


def bits(values):
    result = ""

    for v in values:
        result += str(int(v.data >= 0.5))

    return result


data = ["00000001", "00000010", "00000100", "00001000",
        "00010000", "00100000", "01000000", "10000000"]

random.seed(1)

w1, b1 = make_layer(8, 3)
w2, b2 = make_layer(3, 8)

params = b1 + b2
for row in w1 + w2:
    params += row

for epoch in range(3000):
    total = 0

    for p in params:
        p.grad = 0

    for s in data:
        nodes.clear()

        x = [Value(int(bit)) for bit in s]

        h = layer(x, w1, b1)
        y = layer(h, w2, b2)

        loss = Value(0)

        for i in range(8):
            diff = add(y[i], Value(-int(s[i])))
            loss = add(loss, mul(diff, diff))

        # push hidden values to 0 or 1 so the codes come out clean
        for v in h:
            gap = add(Value(1), mul(Value(-1), v))
            loss = add(loss, mul(Value(0.1), mul(v, gap)))

        total += loss.data
        backward(loss)

    for p in params:
        p.data -= p.grad

    if epoch % 500 == 0 or epoch == 2999:
        print("Epoch:", epoch, "Loss:", round(total, 4))


mistakes = 0
codes = set()

print("Input     Output    Code")

for s in data:
    nodes.clear()

    h = layer([Value(int(bit)) for bit in s], w1, b1)
    y = layer(h, w2, b2)

    code = bits(h)
    output = bits(y)

    if output != s:
        mistakes += 1

    codes.add(code)
    print(s, output, code)

print("Mistakes:", mistakes)
print("Unique codes:", len(codes))
