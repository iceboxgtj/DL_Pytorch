import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(0)

# 규칙 있는 더미 데이터 생성
# x: (N, 2)  -> 두 숫자
N = 2000
x = torch.rand(N, 2)

# y: (N,)  -> 0 or 1
# 규칙: a+b>1 이면 1
y = (x[:, 0] + x[:, 1] > 1.0).long()

# Train / Test 분리
perm = torch.randperm(N)
train_size = int(N * 0.8)
train_idx = perm[:train_size]
test_idx = perm[train_size:]

x_train, y_train = x[train_idx], y[train_idx]
x_test, y_test = x[test_idx], y[test_idx]

model = nn.Sequential(
    nn.Linear(2, 16),
    nn.ReLU(),
    nn.Linear(16, 2)
)


# 손실 함수 정의
criterion = nn.CrossEntropyLoss()

# 옵티마이저 정의
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


epochs = 500
for epoch in range(epochs):
    # Forward Pass: 예측 수행
    out = model(x_train)

    # Loss 계산
    loss = criterion(out, y_train)

    # Backward Pass: 그래디언트 계산
    optimizer.zero_grad() # 이전 그래디언트 초기화
    loss.backward() # 역전파 수행

    # 가중치 업데이트
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        with torch.no_grad():
            pred = out.argmax(dim=1)
            acc = (pred == y_train).float().mean().item()
        print(f"Epoch {epoch+1}, Loss {loss.item():.4f}, Train Acc {acc:.4f}")


# 테스트 정확도 확인
model.eval()
with torch.no_grad():
    out_test = model(x_test)
    pred_test = out_test.argmax(dim=1)
    test_acc = (pred_test == y_test).float().mean().item()

print(f"Test Acc: {test_acc:.4f}")

# "직접 입력" 테스트 (몇 개 찍어보기)
with torch.no_grad():
    samples = torch.tensor([
        [0.2, 0.3],  # 합 0.5 -> 0
        [0.6, 0.6],  # 합 1.2 -> 1
        [0.9, 0.05], # 합 0.95 -> 0
        [0.51, 0.51] # 합 1.02 -> 1
        #여기에 아무 숫자 쌍을 넣어서 확인
    ])

    logits = model(samples)
    preds = logits.argmax(dim=1)

print("Manual Test")
for i in range(len(samples)):
    a = samples[i, 0].item()
    b = samples[i, 1].item()
    rule = 1 if a + b > 1.0 else 0
    print(f"x=({a:.2f},{b:.2f})  rule={rule}  pred={preds[i].item()}")
