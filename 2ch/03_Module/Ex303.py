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

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # 합성곱 레이어들
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)  # 3은 RGB3채널 16은 16->32->64... 등 초기에는 16(간단한특징) 뒤로갈수록 높인다
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        #입력채널 3-> 16 2단계 입력채널 16-> 32 (이렇게 32특성으로 나옴 8X8은 pool을 통해 32X32가 2번 줄어들어 나옴)

        # 풀링 레이어
        self.pool = nn.MaxPool2d(2, 2) # 가장 큰 특징만 남기는 연산 이미지를 절반으로 축소

        # 완전 연결 레이어
        self.fc1 = nn.Linear(32 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # Conv -> ReLU -> Pool 반복
        x = self.pool(torch.relu(self.conv1(x)))  #입력이미지 32X32 -> 16X16
        x = self.pool(torch.relu(self.conv2(x)))  #입력이미지 16X16 -> 8X8로 변경

        # Flatten
        x = x.view(-1, 32 * 8 * 8)

        # Fully Connected
        x = torch.relu(self.fc1(x)) #아래처럼 풀어쓰는거와 동일
        #x = self.fc1(x)
        #x = torch.relu(x)

        x = self.fc2(x)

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

cnnmodel = SimpleCNN()
count_parameters(cnnmodel)


# 출력:
# Input shape: torch.Size([32, 10])
# After fc1: torch.Size([32, 20])
# After ReLU: torch.Size([32, 20])
# After fc2: torch.Size([32, 2])

print("CNN output:", cnnmodel(torch.rand(2, 3, 32, 32)).shape)
