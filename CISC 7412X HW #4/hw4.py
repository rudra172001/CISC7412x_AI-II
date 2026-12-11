import torch
import torch.nn as nn

data = ["00000001", "00000010", "00000100", "00001000",
        "00010000", "00100000", "01000000", "10000000"]

x = torch.tensor([[int(b) for b in s] for s in data], dtype=torch.float32)
target = x.argmax(dim=1)   # position of the 1 in each input

torch.manual_seed(1)

model = nn.Sequential(
    nn.Linear(8, 3),
    nn.Sigmoid(),
    nn.Linear(3, 8),
    nn.Softmax(dim=1),
)

# xavier init
nn.init.xavier_uniform_(model[0].weight)
nn.init.zeros_(model[0].bias)
nn.init.xavier_uniform_(model[2].weight)
nn.init.zeros_(model[2].bias)

opt = torch.optim.Adam(model.parameters(), lr=0.01)

epochs = 5000
for epoch in range(epochs):
    out = model(x)
    loss = ((out - x) ** 2).mean()

    opt.zero_grad()
    loss.backward()
    opt.step()

    with torch.no_grad():
        correct = (model(x).argmax(dim=1) == target).sum().item()

    if epoch % 100 == 0:
        print("Epoch:", epoch, "Loss:", round(loss.item(), 4), "Correct:", correct)

    if correct == 8:
        print("Epoch:", epoch, "Loss:", round(loss.item(), 4), "Correct:", correct)
        break
    

print("Input     Output    Code")
mistakes = 0

with torch.no_grad():
    hidden = model[1](model[0](x))
    out = model(x)

for i in range(8):
    bits = ["0"] * 8
    bits[out[i].argmax().item()] = "1"
    output = "".join(bits)

    code = ""
    for h in hidden[i]:
        code += str(int(h.item() >= 0.5))

    if output != data[i]:
        mistakes += 1

    print(data[i], output, code)

print("Mistakes:", mistakes)