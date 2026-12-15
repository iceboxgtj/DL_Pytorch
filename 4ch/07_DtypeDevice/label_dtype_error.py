import torch
from torch import nn
outputs = torch.randn(4, 3)
labels = torch.tensor([0, 1, 2, 0], dtype=torch.float32)
criterion = nn.CrossEntropyLoss()
try:
    criterion(outputs, labels)
except RuntimeError as e:
    print("의도적 dtype 오류:", e)
print("수정 Loss:", criterion(outputs, labels.long()).item())
