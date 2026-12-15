# PDF 74 | Linear
import torch
import torch.nn as nn

if __name__ == "__main__":
    x = torch.randn(4, 784)
    linear = nn.Linear(784, 9)
    y = linear(x)

    print("Input shape :", x.shape)
    print("Output shape:", y.shape)
