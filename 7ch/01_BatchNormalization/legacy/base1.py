from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt

import torch.optim as optim

import random
# =========================
# 랜덤 시드 고정
# =========================
seed = 42

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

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

# 전처리
df["waferMap_resized"] = df["waferMap"].apply(resize_wafer)
df["waferMap_norm"] = df["waferMap_resized"].apply(lambda x: x / 2.0)
df["failureTypeName"] = df["failureType"].apply(normalize_label)
df = df.dropna(subset=["failureTypeName"]).reset_index(drop=True)

# ==============================
# 입력 데이터 / 라벨 준비
# ==============================
X = np.stack(df["waferMap_norm"].values)
y = df["failureTypeName"].values

le = LabelEncoder()
y_encoded = le.fit_transform(y)

# train / test 분리
X_train, X_test, y_train_raw, y_test_raw = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# 같은 라벨 매핑 적용
y_train = le.transform(y_train_raw)
y_test = le.transform(y_test_raw)

# numpy -> tensor 변환
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

# CNN 입력용 채널 차원 추가
X_train_tensor = X_train_tensor.unsqueeze(1)
X_test_tensor = X_test_tensor.unsqueeze(1)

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
# BatchNorm 없는 기본 CNN
# ==============================
class BasicCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(32 * 7 * 7, num_classes)

    def forward(self, x):
        print("입력:", x.shape)

        x = self.conv1(x)
        print("conv1 후:", x.shape)

        x = self.relu(x)
        x = self.pool(x)
        print("pool1 후:", x.shape)

        x = self.conv2(x)
        print("conv2 후:", x.shape)

        x = self.relu(x)
        x = self.pool(x)
        print("pool2 후:", x.shape)

        x = self.flatten(x)
        print("flatten 후:", x.shape)

        x = self.fc(x)
        print("fc 후:", x.shape)

        return x

# ==============================
# 모델 생성 및 배치 1개 확인
# ==============================
model = BasicCNN(num_classes=len(le.classes_))

images, labels = next(iter(train_loader))
outputs = model(images)

print("라벨 shape:", labels.shape)
print("최종 출력 shape:", outputs.shape)
print("클래스 수:", len(le.classes_))
print("클래스 목록:", le.classes_)

# ==============================
# Feature Map 시각화 (Conv1)
# ==============================


with torch.no_grad():
    conv1_out = model.conv1(images)

feature = conv1_out[0]  # 첫번째 이미지

plt.figure(figsize=(10,6))
for i in range(16):
    plt.subplot(4,4,i+1)
    plt.imshow(feature[i].cpu(), cmap="gray")
    plt.axis("off")

plt.suptitle("Conv1 Feature Maps (16 channels)")



# ==============================
# Feature Map 시각화 (Conv2)
# ==============================

with torch.no_grad():
    x = model.relu(model.conv1(images))
    x = model.pool(x)
    conv2_out = model.conv2(x)

feature = conv2_out[0]

plt.figure(figsize=(12,8))
for i in range(16):
    plt.subplot(4,4,i+1)
    plt.imshow(feature[i].cpu(), cmap="gray")
    plt.axis("off")

plt.suptitle("Conv2 Feature Maps (32 channels PART)")



# ==============================
# Conv 출력 값 분포 확인
# ==============================

values = conv2_out.cpu().numpy().flatten()

plt.figure(figsize=(6,4))
plt.hist(values, bins=50)
plt.title("Conv2 Output Distribution (Before BatchNorm)")
plt.xlabel("activation value")
plt.ylabel("count")
plt.show()