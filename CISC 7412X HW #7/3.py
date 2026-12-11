data = [0.12, -0.34, 0.56, 0.08, -0.19, 0.42, -0.67, 0.23, 0.91, -0.11,
        0.03, -0.05, 0.14, -0.28, 0.37, -0.44, 0.62, -0.73, 0.18, -0.09,
        0.31, -0.52, 0.77, -0.16, 0.04, 0.25, -0.38, 0.49, -0.81, 0.13,
        0.07, -0.22, 0.45, -0.61, 0.86, -0.31, 0.17, -0.04, 0.68, -0.93,
        0.21, -0.47, 0.33, -0.12, 0.58, -0.26, 0.09, -0.39, 0.72, -0.15,
        0.41, -0.64, 0.19, -0.08, 0.53, -0.29, 0.11, -0.56, 0.84, -0.18,
        0.27, -0.43, 0.65, -0.21, 0.05, -0.33, 0.48, -0.76, 0.15, -0.06,
        0.36, -0.51, 0.79, -0.13, 0.24, -0.41, 0.59, -0.87, 0.10, -0.17,
        0.02, -0.02, 0.06, -0.07, 0.01, -0.01, 0.04, -0.03, 0.08, -0.09,
        12.0, -9.0, 7.5, -6.0, 4.5, -3.5, 2.8, -2.2, 1.7, -1.3]


def errors(original, rebuilt):
    diffs = []
    for a, b in zip(original, rebuilt):
        diffs.append(abs(a - b))
    mae = sum(diffs) / len(diffs)
    mse = sum(d * d for d in diffs) / len(diffs)
    return mae, mse, max(diffs)


# part 3: clip first, then symmetric 4-bit
def clip_symmetric(values, limit, bits):
    qmax = 2 ** (bits - 1) - 1          # 4 bits -> -7 to 7
    clipped = []
    for v in values:
        clipped.append(max(-limit, min(limit, v)))

    scale = max(abs(v) for v in clipped) / qmax

    rebuilt = []
    for v in clipped:
        q = round(v / scale)
        q = max(-qmax, min(qmax, q))
        rebuilt.append(q * scale)
    return rebuilt, scale


print("Part 3: clipping + symmetric 4-bit")
print("range     scale      MAE       MSE       max error")
for limit in [1, 2, 4]:
    rebuilt, scale = clip_symmetric(data, limit, 4)
    mae, mse, worst = errors(data, rebuilt)     # compare with the original, unclipped values
    print(f"[-{limit},{limit}]{'':<3} {scale:<10.4f} {mae:<9.4f} {mse:<9.4f} {worst:.4f}")