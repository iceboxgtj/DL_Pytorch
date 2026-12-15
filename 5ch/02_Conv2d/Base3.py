# PDF 35–38 | Padding 단독
import torch
import torch.nn as nn

torch.manual_seed(42)
x = torch.randn(1, 1, 28, 28)
for padding in (0, 1):
    conv = nn.Conv2d(1, 4, 3, padding=padding)
    print(padding, conv(x).shape)
