import torch
import torch.nn as nn
model = nn.Conv2d(1, 16, 3)
x = torch.rand(32, 28, 28)
try:
    model(x)
except RuntimeError as e:
    print("의도적 채널 오류:", e)
print("수정:", model(x.unsqueeze(1)).shape)
