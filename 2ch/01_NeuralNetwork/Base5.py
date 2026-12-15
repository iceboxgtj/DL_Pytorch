import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

torch.manual_seed(0)


# 간단한 2차원 데이터 생성
N = 200

X_train = torch.randn(N, 2)  # 2차원 점 생성

# x1 + x2 > 0 이면 1, 아니면 0
y_train = (X_train[:, 0] + X_train[:, 1] > 0).long() 

# 간단한 선형 모델 정의

model = nn.Linear(2, 2) # 입력 2차원, 출력 2클래스



# 손실 함수와 최적화 도구
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

loss_history = []

# 학습 루프
for epoch in range(5000):
    optimizer.zero_grad()
    outputs = model(X_train) #원시 예측 점수
    loss = criterion(outputs, y_train) #원시 예측 점수와 정답 라벨을 이용해 손실 계산
    loss.backward()
    optimizer.step()

    # 손실 기록
    loss_history.append(loss.item())

    if (epoch + 1) % 100 == 0:
        print(f'Epoch [{epoch+1}/5000], Loss: {loss.item():.4f}')

plt.figure(figsize=(10, 5))
plt.plot(loss_history)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Over Time')
plt.grid(True)
plt.show()
