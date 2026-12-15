from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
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
# BatchNorm이 추가된 CNN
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
        print("입력:", x.shape)

        x = self.conv1(x)
        print("conv1 후:", x.shape)

        x = self.bn1(x)
        print("bn1 후:", x.shape)

        x = self.relu(x)
        x = self.pool(x)
        print("pool1 후:", x.shape)

        x = self.conv2(x)
        print("conv2 후:", x.shape)

        x = self.bn2(x)
        print("bn2 후:", x.shape)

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
model = BatchNormCNN(num_classes=len(le.classes_))

images, labels = next(iter(train_loader))
outputs = model(images)

print("라벨 shape:", labels.shape)
print("최종 출력 shape:", outputs.shape)
print("클래스 수:", len(le.classes_))
print("클래스 목록:", le.classes_)


# ==============================
# BatchNorm 전 / 후 값 분포 비교
# ==============================
model.eval()

with torch.no_grad():
    x = images

    conv1_out = model.conv1(x)
    bn1_out = model.bn1(conv1_out)

    x1 = model.relu(bn1_out)
    x1 = model.pool(x1)

    conv2_out = model.conv2(x1)
    bn2_out = model.bn2(conv2_out)

conv1_values = conv1_out.cpu().numpy().flatten()
bn1_values = bn1_out.cpu().numpy().flatten()

conv2_values = conv2_out.cpu().numpy().flatten()
bn2_values = bn2_out.cpu().numpy().flatten()

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.hist(conv1_values, bins=50)
plt.title("Conv1 Output Distribution (Before BN)")
plt.xlabel("value")
plt.ylabel("count")

plt.subplot(1, 2, 2)
plt.hist(bn1_values, bins=50)
plt.title("BN1 Output Distribution (After BN)")
plt.xlabel("value")
plt.ylabel("count")

plt.tight_layout()



plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.hist(conv2_values, bins=50)
plt.title("Conv2 Output Distribution (Before BN)")
plt.xlabel("value")
plt.ylabel("count")

plt.subplot(1, 2, 2)
plt.hist(bn2_values, bins=50)
plt.title("BN2 Output Distribution (After BN)")
plt.xlabel("value")
plt.ylabel("count")

plt.tight_layout()



# ==============================
# Conv1 / BN1 Feature Map 비교 
# ==============================

sample_conv1 = conv1_out[0]
sample_bn1 = bn1_out[0]

channels = 8  # 비교할 채널 수

plt.figure(figsize=(12, 3 * channels))

for i in range(channels):

    # Conv
    plt.subplot(channels, 2, 2*i + 1)
    plt.imshow(sample_conv1[i].cpu(), cmap="gray")
    plt.title(f"Conv1 ch{i}")
    plt.axis("off")

    # BN
    plt.subplot(channels, 2, 2*i + 2)
    plt.imshow(sample_bn1[i].cpu(), cmap="gray")
    plt.title(f"BN1 ch{i}")
    plt.axis("off")

plt.suptitle("Conv1 vs BatchNorm1 Feature Maps")
plt.tight_layout()



# ==============================
# Conv2 / BN2 Feature Map 비교
# ==============================
sample_conv2 = conv2_out[0]
sample_bn2 = bn2_out[0]

channels = 8

plt.figure(figsize=(12, 3 * channels))

for i in range(channels):

    # Conv
    plt.subplot(channels, 2, 2*i + 1)
    plt.imshow(sample_conv2[i].cpu(), cmap="gray")
    plt.title(f"Conv2 ch{i}")
    plt.axis("off")

    # BN
    plt.subplot(channels, 2, 2*i + 2)
    plt.imshow(sample_bn2[i].cpu(), cmap="gray")
    plt.title(f"BN2 ch{i}")
    plt.axis("off")

plt.suptitle("Conv2 vs BatchNorm2 Feature Maps")
plt.tight_layout()
plt.show()

# ==============================
# 평균 / 표준편차 간단 출력
# ==============================
print("=== Conv1 / BN1 통계 ===")
print("Conv1 평균:", conv1_values.mean())
print("Conv1 표준편차:", conv1_values.std())
print("BN1 평균:", bn1_values.mean())
print("BN1 표준편차:", bn1_values.std())

print()

print("=== Conv2 / BN2 통계 ===")
print("Conv2 평균:", conv2_values.mean())
print("Conv2 표준편차:", conv2_values.std())
print("BN2 평균:", bn2_values.mean())
print("BN2 표준편차:", bn2_values.std())