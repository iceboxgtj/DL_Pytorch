import torch
import torch.nn as nn

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 20)
        self.fc2 = nn.Linear(20, 2)

    def forward(self, x):
        print(f"Input shape: {x.shape}")

        x = self.fc1(x)
        print(f"After fc1: {x.shape}")

        x = torch.relu(x)
        print(f"After ReLU: {x.shape}")

        x = self.fc2(x)
        print(f"After fc2: {x.shape}")

        return x
# 전체 파라미터 개수 계산 함수
def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"총 파라미터 개수: {total:,}")
    print(f"학습 가능한 파라미터: {trainable:,}")
    return total

# 사용 예시
model = SimpleMLP()
count_parameters(model)

# 출력:
# 총 파라미터 개수: 262
# 학습 가능한 파라미터: 262

# 상세 분석
# fc1: (10 * 20) + 20 = 220 (가중치 + 편향)
# fc2: (20 * 2) + 2 = 42
# 합계: 220 + 42 = 262
