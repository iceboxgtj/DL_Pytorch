import torch
from torch import nn
model = nn.Linear(4, 3)
x = torch.randn(2, 4, dtype=torch.float64)
try:
    model(x)
except RuntimeError as e:
    print("의도적 dtype 오류:", e)
print("수정:", model(x.float()).shape)
