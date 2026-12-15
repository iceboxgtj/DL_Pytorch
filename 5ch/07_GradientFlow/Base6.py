# PDF 147–149 | Gradient 시각화
import torch
import torch.nn as nn

torch.manual_seed(42)
import matplotlib.pyplot as plt
model = nn.Sequential(nn.Linear(20, 10), nn.ReLU(), nn.Linear(10, 3))
loss = nn.CrossEntropyLoss()(model(torch.randn(4, 20)), torch.tensor([0, 1, 2, 0]))
loss.backward()
names = []
values = []
for name, param in model.named_parameters():
    if param.grad is not None:
        names.append(name)
        values.append(param.grad.abs().mean().item())
plt.bar(names, values)
plt.ylabel("Mean absolute gradient")
plt.tight_layout()
plt.show()
