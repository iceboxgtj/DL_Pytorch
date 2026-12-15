# PDF 125–126 | 연습 문제 정답
import torch
import torch.nn as nn

torch.manual_seed(42)
model = nn.Sequential(
    nn.Conv2d(3, 32, 5, padding=2), nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(64 * 16 * 16, 10)
)
x = torch.randn(4, 3, 64, 64)
for layer in model:
    x = layer(x)
    print(layer.__class__.__name__, x.shape)
