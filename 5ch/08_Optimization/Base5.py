# PDF 162–164, 170 | 채널별 파라미터 비교
import torch
import torch.nn as nn

torch.manual_seed(42)
for c in (8, 16, 32, 64):
    model = nn.Sequential(
        nn.Conv2d(1, c, 3, padding=1), nn.MaxPool2d(2),
        nn.Conv2d(c, 2 * c, 3, padding=1), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(2 * c * 7 * 7, 9)
    )
    print(c, sum(p.numel() for p in model.parameters()))
    for name, p in model.named_parameters():
        print(name, p.numel())
