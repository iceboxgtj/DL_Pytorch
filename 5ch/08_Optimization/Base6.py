# PDF 166, 170 | no_grad 시간 비교 (환경 의존)
import torch
import torch.nn as nn

torch.manual_seed(42)
import time
model = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
model.eval()
x = torch.randn(32, 1, 28, 28)
for enabled in (True, False):
    with torch.set_grad_enabled(enabled):
        for _ in range(5):
            model(x)
        start = time.perf_counter()
        for _ in range(30):
            y = model(x)
        print("grad enabled:", enabled, "ms:", (time.perf_counter() - start) / 30 * 1000, "requires_grad:", y.requires_grad)
