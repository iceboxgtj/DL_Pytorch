import torch

x = torch.rand((28, 28))
print(x)
x = x.view(1, 1, 28, 28)
print(x)
