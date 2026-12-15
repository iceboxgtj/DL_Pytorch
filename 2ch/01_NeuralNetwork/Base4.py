import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(0)

# ---------------------------------
# 1) 비선형 데이터 생성: XOR
# ---------------------------------
# XOR 규칙:
# (0,0)->0, (1,1)->0, (0,1)->1, (1,0)->1


N = 400
X = torch.rand(N, 2) * 2 - 1  # [-1, 1] 범위의 2D 점 rand(N) => 0~1사이 랜덤 N개 rand(N,2) 2차원으로 0~1사이 랜덤
# *2하고 -1을 하면 -1~1 사이의 랜덤값 쌍... x,y모두 랜덤
y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).long()  # XOR: 부호가 다르면 1, 같으면 0

# ---------------------------------
# 모델 2개 정의
# ---------------------------------
class LinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 10) #입력차원2 출력차원 10(이건 적당한크기)
        self.fc2 = nn.Linear(10, 2) #다시 출력을 우리가 원하는차원으로 

    def forward(self, x):
        x = self.fc1(x)
        x = self.fc2(x)
        return x


class ReLUModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 10)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(10, 2)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


# ---------------------------------
# 학습 루프
# ---------------------------------
def train_model(model, X_train, y_train, epochs=2000, lr=0.1):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr) #lr은 한번에 얼마나 움직일것인지

    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 200 == 0:
            with torch.no_grad():
                pred = torch.argmax(outputs, dim=1)
                acc = (pred == y_train).float().mean().item()
            print(f"Epoch [{epoch+1}/{epochs}]  Loss: {loss.item():.4f}  Acc: {acc:.4f}")

    with torch.no_grad():
        outputs = model(X_train)
        pred = torch.argmax(outputs, dim=1)
        acc = (pred == y_train).float().mean().item()

    return acc


# ---------------------------------
# 비교 실행
# ---------------------------------
print("=== (A) 선형 모델만 사용 ===")
acc_linear = train_model(LinearModel(), X, y, epochs=2000, lr=0.1)
print("Final Accuracy (Linear):", acc_linear)

print("\n=== (B) ReLU 추가 모델 ===")
acc_relu = train_model(ReLUModel(), X, y, epochs=2000, lr=0.1)
print("Final Accuracy (ReLU):", acc_relu)
