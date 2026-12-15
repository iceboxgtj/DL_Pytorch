import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

class GoodCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()

        self.bn1 = nn.BatchNorm2d(16)
        self.bn2 = nn.BatchNorm2d(32)
        self.dropout = nn.Dropout(0.5)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)

        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)

        x = self.global_pool(x)
        x = x.view(x.size(0), -1)

        x = self.dropout(x)
        x = self.fc(x)
        return x

# ==============================
# 1. 저장된 state_dict 불러오기
# ==============================
checkpoint = torch.load("wafer_cnn_ori.pth", map_location="cpu", weights_only=False)
state = checkpoint["model_state_dict"]
train_classes = checkpoint["classes"]

print("저장된 state_dict 항목:")
for key in state.keys():
    print(f"{key:25s} {tuple(state[key].shape)}")

# 저장된 fc.bias 크기로 클래스 수 자동 판별
#num_classes = state["fc.bias"].shape[0]
num_classes = len(train_classes)
print(f"\n저장된 모델 클래스 수: {num_classes}")

# ==============================
# 2. 같은 구조의 모델 다시 생성
# ==============================
model = GoodCNN(num_classes)

#  모델에 가중치 적용
model.load_state_dict(state)

# 추론 모드 전환
model.eval()

print("\n저장된 모델 로드 완료")

# ==============================
# 3. 더미 입력 1개 생성
# ==============================
dummy_input = torch.rand(1, 1, 28, 28)

print("\n더미 입력 shape:", dummy_input.shape)

# ==============================
# 4. 예측 수행
# ==============================
with torch.no_grad():
    output = model(dummy_input)
    probs = torch.softmax(output, dim=1)
    pred_class = torch.argmax(probs, dim=1).item()

print("출력 shape:", output.shape)
print("예측 클래스 번호:", pred_class)
print("클래스별 확률:")
print(probs.numpy())

# ==============================
# 5. 입력 이미지 시각화
# ==============================
plt.figure(figsize=(4, 4))
plt.imshow(dummy_input[0, 0].numpy(), cmap="gray")
plt.title(f"Dummy Wafer Input\nPredicted Class: {pred_class}")
plt.axis("off")
plt.show()

# ==============================
# 6. 예측 확률 시각화
# ==============================
class_indices = np.arange(num_classes)
prob_values = probs[0].numpy()

plt.figure(figsize=(8, 4))
plt.bar(class_indices, prob_values)
plt.xticks(class_indices)
plt.xlabel("Class Index")
plt.ylabel("Probability")
plt.title("Prediction Probability by Class")
plt.ylim(0, 1)
plt.grid(True, axis="y")
plt.show()