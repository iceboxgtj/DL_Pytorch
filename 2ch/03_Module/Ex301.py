import torch
import torch.nn as nn

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 20)  #특성10 입력 출력 20
        self.fc2 = nn.Linear(20, 2)   #특성 20 입력 출력 2

    def forward(self, x):
        print(f"Input shape: {x.shape}")

        x = self.fc1(x)
        print(f"After fc1: {x.shape}")

        x = torch.relu(x)
        print(f"After ReLU: {x.shape}")

        x = self.fc2(x)
        print(f"After fc2: {x.shape}")

        return x

# 모델 생성 및 테스트
model = SimpleMLP()
x = torch.randn(32, 10)  #배치(총샘플수) 32 특성10 rand와 randn의 차이는 randn은 표준정규분포에서 샘플링 평균 0 표준편차 1
output = model(x)

# 출력:
# Input shape: torch.Size([32, 10])
# After fc1: torch.Size([32, 20])
# After ReLU: torch.Size([32, 20])
# After fc2: torch.Size([32, 2])
