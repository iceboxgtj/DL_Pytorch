import torch
import torch.nn as nn

# 입력 데이터: 배치 크기 32, 특성 784개
x = torch.rand((32, 784))

# 레이블: 0부터 9까지의 정수 (10개 클래스)
y = torch.randint(0, 10, (32,))

# 모델 정의
model = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

# 손실 함수와 옵티마이저
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# 학습 루프
epochs = 10
for epoch in range(epochs):

    # Forward
    output = model(x)
    loss = criterion(output, y)

    # Backward
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 2 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")
