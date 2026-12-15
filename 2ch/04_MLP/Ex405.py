import torch
import torch.nn as nn
import torch.optim as optim

# 입력 데이터: 배치 크기 32, 특성 784개
x = torch.rand((32, 784))

# 레이블: 0부터 9까지의 정수 (10개 클래스)
y = torch.randint(0, 10, (32,))



model = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)


# 손실 함수 정의
criterion = nn.CrossEntropyLoss()

# 옵티마이저 정의
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# Forward Pass: 예측 수행
output = model(x)

# Loss 계산
loss = criterion(output, y)

# Backward Pass: 그래디언트 계산
optimizer.zero_grad() # 이전 그래디언트 초기화
loss.backward() # 역전파 수행

# 가중치 업데이트
optimizer.step()

print(f"Loss: {loss.item():.4f}")
