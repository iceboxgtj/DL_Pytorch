# PDF 134 | requires_grad
import torch
import torch.nn as nn

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 5)
        self.fc2 = nn.Linear(5, 2)

    def forward(self, x):
        x = self.fc1(x)
        x = self.fc2(x)
        return x

model = SimpleModel()

# 모든 파라미터의 requires_grad 확인
for name, param in model.named_parameters():
    print(f"{name}: requires_grad={param.requires_grad}")
