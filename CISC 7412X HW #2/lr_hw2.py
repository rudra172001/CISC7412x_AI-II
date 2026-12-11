import numpy as np

def load_data(path):
    X = []
    y = []
    f = open(path)
    for line in f:
        row = line.strip().split(",")
        if len(row) < 32:
            continue
        # mean texture, mean smoothness, mean area
        X.append([float(row[3]), float(row[6]), float(row[5])])
        if row[1] == "M":
            y.append(1)
        else:
            y.append(0)
    f.close()
    return np.array(X), np.array(y)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

X, y = load_data("breast+cancer+wisconsin+diagnostic/wdbc.data")

            ## shuffle, then 80% train / 20% test

order = np.arange(len(y))
np.random.shuffle(order)
X = X[order]
y = y[order]
split = int(len(y) * 0.8)
X_train, y_train = X[:split], y[:split]
X_test, y_test = X[split:], y[split:]

                    ## scale the features
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

w = np.random.randn(3)
b = np.random.randn()
lr = 0.1
epochs = 1000
n = len(y_train)

for i in range(epochs):
    dw = np.zeros(3)
    db = 0

    for j in range(n):
        z = X_train[j][0]*w[0] + X_train[j][1]*w[1] + X_train[j][2]*w[2] + b
        p = sigmoid(z)
        error = p - y_train[j]

        dw[0] += error * X_train[j][0]
        dw[1] += error * X_train[j][1]
        dw[2] += error * X_train[j][2]
        db += error
    for k in range(3):
        w[k] = w[k] - lr * dw[k] / n

    b = b - lr * db / n

pred = []

for x in X_test:
    z = x[0]*w[0] + x[1]*w[1] + x[2]*w[2] + b
    p = sigmoid(z)

    if p >= 0.5:
        pred.append(1)
    else:
        pred.append(0)

correct = 0
for i in range(len(y_test)):
    if pred[i] == y_test[i]:
        correct += 1

accuracy = correct / len(y_test) * 100

print("weights:", w)
print("bias:", round(b, 4))
print("accuracy:", round(accuracy, 2), "%")
