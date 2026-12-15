# PDF 165 | 요소 비교
import torch
import torch.nn as nn

if __name__ == "__main__":
    conv_small = nn.Conv2d(1, 8, kernel_size=3, padding=1)
    conv_large = nn.Conv2d(1, 32, kernel_size=3, padding=1)

    x = torch.randn(1, 1, 28, 28)

    out_small = conv_small(x)
    out_large = conv_large(x)

    print("Small feature elements:", out_small.numel())
    print("Large feature elements:", out_large.numel())
