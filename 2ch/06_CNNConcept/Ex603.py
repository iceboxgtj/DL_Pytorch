import torch
import torch.nn as nn
x = torch.rand(1, 1, 28, 28)
print('Input:', x.shape)
x = nn.Conv2d(1, 16, 3)(x)
print('Conv:', x.shape)
x = nn.MaxPool2d(2)(x)
print('Pool:', x.shape)
