import torch
import torch.nn as nn
x = torch.rand(1, 1, 28, 28)
y = nn.Conv2d(1, 1, 3)(x)
print(y)
print(y.shape)
