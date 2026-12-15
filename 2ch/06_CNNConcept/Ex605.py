import torch
import torch.nn as nn
x = torch.rand(1, 1, 28, 28)
for kernel, padding, stride in [(3, 0, 1), (3, 1, 1), (5, 0, 2)]:
    size = (28 - kernel + 2 * padding) // stride + 1
    y = nn.Conv2d(1, 1, kernel, padding=padding, stride=stride)(x)
    print(kernel, padding, stride, size, y.shape)
