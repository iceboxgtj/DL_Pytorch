# PDF 35 | Stride 단독
import torch
import torch.nn as nn

torch.manual_seed(42)
x = torch.randn(1, 1, 28, 28)
for stride in (1, 2, 3):
    conv = nn.Conv2d(1, 4, 3, padding=1, stride=stride)
    print(stride, conv(x).shape)
