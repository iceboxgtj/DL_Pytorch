# PDF 73 | Flatten
import torch
import torch.nn as nn

if __name__ == "__main__":
    x = torch.randn(2, 16, 7, 7)
    flatten = nn.Flatten()
    y = flatten(x)

    print("Input shape :", x.shape)
    print("Output shape:", y.shape)
