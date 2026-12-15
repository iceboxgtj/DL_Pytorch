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

# 저장된 state_dict 불러오기
checkpoint = torch.load("wafer_cnn_ori.pth", map_location="cpu", weights_only=False)

loaded_state = checkpoint["model_state_dict"]
train_classes = checkpoint["classes"]

print("state_dict()에 들어 있는 항목들:")
for key in loaded_state.keys():
    print(f"{key:25s} {tuple(loaded_state[key].shape)}")

# 저장된 fc 크기로 클래스 수 자동 판별

num_classes = loaded_state["fc.bias"].shape[0]

#또는 알고 있는 갯수로 일치 시킨다
#num_classes = 8


model = GoodCNN(num_classes)



print("state_dict()에 들어 있는 항목들:")
for key in loaded_state.keys():
    print(f"{key:25s} {tuple(loaded_state[key].shape)}")

# 모델에 적용
model.load_state_dict(loaded_state)
print("\nstate_dict 로드 완료")

# ==============================
# 첫 번째 conv 필터 시각화
# ==============================
conv1_weights = loaded_state["conv1.weight"].numpy()

plt.figure(figsize=(10, 8))

for i in range(16):
    plt.subplot(4, 4, i + 1)
    plt.imshow(conv1_weights[i, 0], cmap="coolwarm")
    plt.title(f"F{i}")
    plt.axis("off")

plt.suptitle("conv1.weight Filters")
plt.tight_layout()


# ==============================
# 레이어별 파라미터 개수 시각화
# ==============================
names = []
counts = []

for key in loaded_state.keys():
    names.append(key)
    counts.append(loaded_state[key].numel())

plt.figure(figsize=(10, 5))
plt.bar(range(len(names)), counts)
plt.xticks(range(len(names)), names, rotation=45, ha="right")
plt.ylabel("Parameter Count")
plt.title("Parameter Count by state_dict Key")
plt.tight_layout()
plt.show()

# ==============================
# 특정 파라미터 값 일부 출력
# ==============================
print("\nconv1.weight[0][0] 값 일부:")
print(loaded_state["conv1.weight"][0][0])

print("\nfc.bias 값:")
print(loaded_state["fc.bias"])