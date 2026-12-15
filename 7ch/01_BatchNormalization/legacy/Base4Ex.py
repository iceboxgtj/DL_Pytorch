from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt

# 데이터 로드
df = pd.read_pickle("LSWMD.pkl")


def resize_wafer(image):
    return cv2.resize(image, (28, 28), interpolation=cv2.INTER_NEAREST)


def normalize_label(x):
    while isinstance(x, (list, tuple, np.ndarray)):
        if len(x) == 0:
            return None
        x = x[0]
    return str(x)


# ==============================
# 전처리
# ==============================
df["waferMap_resized"] = df["waferMap"].apply(resize_wafer)
df["waferMap_norm"] = df["waferMap_resized"].apply(lambda x: x / 2.0)
df["failureTypeName"] = df["failureType"].apply(normalize_label)
df = df.dropna(subset=["failureTypeName"]).reset_index(drop=True)

X = np.stack(df["waferMap_norm"].values)
y = df["failureTypeName"].values

le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_train, X_test, y_train_raw, y_test_raw = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

y_train = le.transform(y_train_raw)
y_test = le.transform(y_test_raw)

X_train_tensor = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)

y_train_tensor = torch.tensor(y_train, dtype=torch.long)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)


# ==============================
# Dataset / DataLoader
# ==============================
class WaferDataset(Dataset):
    def __init__(self, wafer_maps, labels):
        self.wafer_maps = wafer_maps
        self.labels = labels

    def __len__(self):
        return len(self.wafer_maps)

    def __getitem__(self, idx):
        wafer = self.wafer_maps[idx]
        label = self.labels[idx]
        return wafer, label


train_dataset = WaferDataset(X_train_tensor, y_train_tensor)
test_dataset = WaferDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)


# ==============================
# BatchNormCNN
# ==============================
class BatchNormCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(32 * 7 * 7, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.flatten(x)
        x = self.fc(x)
        return x


# ==============================
# 모델 준비
# ==============================
model = BatchNormCNN(num_classes=len(le.classes_))


# ==============================
# 학습
# ==============================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 5
loss_history = []

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)
    loss_history.append(epoch_loss)
    print(f"Epoch {epoch + 1}/{epochs} - Loss: {epoch_loss:.4f}")


# ==============================
# 학습 loss 그래프
# ==============================
plt.figure(figsize=(8, 5))
plt.plot(range(1, epochs + 1), loss_history, marker="o")
plt.title("BatchNormCNN Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.xticks(range(1, epochs + 1))
plt.grid(True)



# ==============================
# BatchNorm 효과 확인용 배치 추출
# 주의: train() 상태에서 확인해야 현재 배치 기준 정규화가 잘 보임
# ==============================
model.train()

images, labels = next(iter(train_loader))

with torch.no_grad():
    conv1_out = model.conv1(images)
    bn1_out = model.bn1(conv1_out)

    x = model.relu(bn1_out)
    x = model.pool(x)

    conv2_out = model.conv2(x)
    bn2_out = model.bn2(conv2_out)


# ==============================
# 채널별 평균 계산
# ==============================
conv1_channel_means = conv1_out.mean(dim=(0, 2, 3)).cpu().numpy()
bn1_channel_means = bn1_out.mean(dim=(0, 2, 3)).cpu().numpy()

conv2_channel_means = conv2_out.mean(dim=(0, 2, 3)).cpu().numpy()
bn2_channel_means = bn2_out.mean(dim=(0, 2, 3)).cpu().numpy()

channels1 = np.arange(len(conv1_channel_means))
channels2 = np.arange(len(conv2_channel_means))


# ==============================
# 채널별 평균 출력
# ==============================
print("=== Conv1 채널별 평균 ===")
for i, v in enumerate(conv1_channel_means):
    print(f"채널 {i:2d}: {v:.6f}")

print()

print("=== BatchNorm1 채널별 평균 ===")
for i, v in enumerate(bn1_channel_means):
    print(f"채널 {i:2d}: {v:.6f}")

print()

print("=== Conv2 채널별 평균 ===")
for i, v in enumerate(conv2_channel_means):
    print(f"채널 {i:2d}: {v:.6f}")

print()

print("=== BatchNorm2 채널별 평균 ===")
for i, v in enumerate(bn2_channel_means):
    print(f"채널 {i:2d}: {v:.6f}")


# ==============================
# Conv1 vs BN1 막대 그래프
# ==============================
plt.figure(figsize=(12, 5))
bar_width = 0.35

plt.bar(channels1 - bar_width / 2, conv1_channel_means, width=bar_width, label="Conv1")
plt.bar(channels1 + bar_width / 2, bn1_channel_means, width=bar_width, label="BatchNorm1")

plt.axhline(0, linestyle="--")
plt.title("Conv1 vs BatchNorm1 Channel-wise Mean")
plt.xlabel("Channel")
plt.ylabel("Mean")
plt.xticks(channels1)
plt.legend()
plt.grid(axis="y")



# ==============================
# Conv2 vs BN2 막대 그래프
# ==============================
plt.figure(figsize=(14, 5))
bar_width = 0.35

plt.bar(channels2 - bar_width / 2, conv2_channel_means, width=bar_width, label="Conv2")
plt.bar(channels2 + bar_width / 2, bn2_channel_means, width=bar_width, label="BatchNorm2")

plt.axhline(0, linestyle="--")
plt.title("Conv2 vs BatchNorm2 Channel-wise Mean")
plt.xlabel("Channel")
plt.ylabel("Mean")
plt.xticks(channels2)
plt.legend()
plt.grid(axis="y")

plt.show()

# ==============================
# 절댓값 평균 비교
# ==============================
conv1_abs_mean = np.mean(np.abs(conv1_channel_means))
bn1_abs_mean = np.mean(np.abs(bn1_channel_means))

conv2_abs_mean = np.mean(np.abs(conv2_channel_means))
bn2_abs_mean = np.mean(np.abs(bn2_channel_means))

print()
print("=== 0에서 떨어진 정도 비교 ===")
print(f"Conv1 채널 평균 절댓값 평균: {conv1_abs_mean:.6f}")
print(f"BatchNorm1 채널 평균 절댓값 평균: {bn1_abs_mean:.6f}")
print(f"Conv2 채널 평균 절댓값 평균: {conv2_abs_mean:.6f}")
print(f"BatchNorm2 채널 평균 절댓값 평균: {bn2_abs_mean:.6f}")