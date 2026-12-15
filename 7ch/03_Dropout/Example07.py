from pathlib import Path
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


class DropoutShapeCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)

        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(32 * 7 * 7, 10)

    def forward(self, x):
        print("입력 shape             :", x.shape)

        x = self.conv1(x)
        print("conv1 후 shape         :", x.shape)

        x = self.relu(x)
        print("relu1 후 shape         :", x.shape)

        x = self.pool(x)
        print("pool1 후 shape         :", x.shape)

        x = self.conv2(x)
        print("conv2 후 shape         :", x.shape)

        x = self.relu(x)
        print("relu2 후 shape         :", x.shape)

        x = self.pool(x)
        print("pool2 후 shape         :", x.shape)

        x = self.flatten(x)
        print("flatten 후 shape       :", x.shape)

        x = self.dropout(x)
        print("dropout 후 shape       :", x.shape)

        x = self.fc(x)
        print("fc 후 shape            :", x.shape)

        return x


# 모델 생성
model = DropoutShapeCNN()

# Dropout 동작 확인을 위해 train 모드
model.train()

# 더미 입력 (배치 1개, 채널 1개, 28x28 이미지)
x = torch.randn(1, 1, 28, 28)

# 순전파
output = model(x)

print("최종 출력 shape        :", output.shape)


# ==============================
# 시각화
# ==============================

spatial_sizes = [28, 28, 14, 14, 7]
labels = ["Input", "After Conv1", "After Pool1", "After Conv2", "After Pool2"]

plt.figure(figsize=(8, 4))
plt.plot(labels, spatial_sizes, marker="o")
plt.title("Spatial Size Change in CNN")
plt.xlabel("Layer")
plt.ylabel("Spatial Size")
plt.grid(True)
plt.show()