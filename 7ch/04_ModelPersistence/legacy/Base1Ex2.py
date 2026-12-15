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

# 웨이퍼 맵 크기 통일
def resize_wafer(image):
    return cv2.resize(image, (28, 28), interpolation=cv2.INTER_NEAREST)

# 라벨 정리
def normalize_label(x):
    while isinstance(x, (list, tuple, np.ndarray)):
        if len(x) == 0:
            return None
        x = x[0]
    return str(x)

# 전처리 적용
df["waferMap_resized"] = df["waferMap"].apply(resize_wafer)
df["waferMap_norm"] = df["waferMap_resized"].apply(lambda x: (x / 2.0).astype(np.float32))
df["failureTypeName"] = df["failureType"].apply(normalize_label)

# 결측 제거
df = df.dropna(subset=["failureTypeName"]).reset_index(drop=True)


# ==============================
# 2. 입력 데이터 준비
#    (언더샘플링 없이 전체 데이터 사용)
# ==============================
X = np.stack(df["waferMap_norm"].values)
y = df["failureTypeName"].values

le = LabelEncoder()
y_encoded = le.fit_transform(y)

print("\n=== Final Classes ===")
print(le.classes_)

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

# ==============================
# 3. 클래스 가중치 계산
#    train 데이터 기준으로 계산
# ==============================
train_class_counts = pd.Series(y_train_raw).value_counts()

print("\n=== Train Class Counts ===")
print(train_class_counts)

class_weights = []

for class_name in le.classes_:
    count = train_class_counts[class_name]
    weight = 1.0 / count
    class_weights.append(weight)

class_weights = np.array(class_weights, dtype=np.float32)

# weight 스케일 정리(평균 1로 맞춤)
class_weights = class_weights / class_weights.mean()

class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)

print("\n=== Class Weights ===")
for class_name, weight in zip(le.classes_, class_weights):
    print(f"{class_name}: {weight:.4f}")

# numpy -> tensor 변환
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

# CNN 입력 형태로 채널 차원 추가
X_train_tensor = X_train_tensor.unsqueeze(1)
X_test_tensor = X_test_tensor.unsqueeze(1)

# 라벨 tensor 변환
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

class WaferDataset(Dataset):
    def __init__(self, wafer_maps, labels, transform=None):
        self.wafer_maps = wafer_maps
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.wafer_maps)

    def __getitem__(self, idx):
        wafer = self.wafer_maps[idx]
        label = self.labels[idx]

        if self.transform is not None:
            wafer = self.transform(wafer)

        return wafer, label

# Dataset 생성
train_dataset = WaferDataset(X_train_tensor, y_train_tensor)
test_dataset = WaferDataset(X_test_tensor, y_test_tensor)

# DataLoader 생성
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

num_classes = len(le.classes_)
model = GoodCNN(num_classes)

# 배치 하나만 꺼내서 에러 확인
images, labels = next(iter(train_loader))

print("\n입력 shape:", images.shape)

try:
    outputs = model(images)
    print("출력 shape:", outputs.shape)
except Exception as e:
    print("\n에러 발생!")
    print(type(e).__name__ + ":", e)

# ==============================
# 4. Loss 함수 (클래스 가중치 적용)
# ==============================
criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

# Optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# loss 저장 리스트
train_losses = []
val_losses = []
train_accs = []
val_accs = []

num_epochs = 60

for epoch in range(num_epochs):

    running_loss = 0.0
    train_correct = 0
    train_total = 0

    # 학습 모드
    model.train()

    for images, labels in train_loader:
        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        preds = torch.argmax(outputs, dim=1)

        train_correct += (preds == labels).sum().item()
        train_total += labels.size(0)

    train_loss = running_loss / len(train_loader)
    train_acc = train_correct / train_total

    train_losses.append(train_loss)
    train_accs.append(train_acc)

    # 검증 단계
    model.eval()

    val_running_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_running_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

    val_loss = val_running_loss / len(test_loader)
    val_acc = val_correct / val_total

    val_losses.append(val_loss)
    val_accs.append(val_acc)

    print(
        f"Epoch {epoch + 1}/{num_epochs} | "
        f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
        f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
    )

# 모델 저장
torch.save({
    "model_state_dict": model.state_dict(),
    "classes": le.classes_
}, "wafer_cnn_ori_weighted.pth")
print("\n모델 저장 완료: wafer_cnn_ori_weighted.pth")

# ==============================
# 5. Loss 시각화
# ==============================
plt.figure(figsize=(8, 5))
plt.plot(train_losses, marker="o", label="Train Loss")
plt.plot(val_losses, marker="s", label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(True)
plt.show()

# ==============================
# 6. Accuracy 시각화
# ==============================
plt.figure(figsize=(8, 5))
plt.plot(train_accs, marker="o", label="Train Accuracy")
plt.plot(val_accs, marker="s", label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.grid(True)
plt.show()

# ==============================
# 7. 테스트 샘플 예측 시각화
# ==============================
model.eval()

sample_images, sample_labels = next(iter(test_loader))

with torch.no_grad():
    sample_outputs = model(sample_images)
    sample_preds = torch.argmax(sample_outputs, dim=1)

plt.figure(figsize=(10, 8))

for i in range(16):
    plt.subplot(4, 4, i + 1)
    plt.imshow(sample_images[i][0].numpy(), cmap="gray")
    true_name = le.inverse_transform([sample_labels[i].item()])[0]
    pred_name = le.inverse_transform([sample_preds[i].item()])[0]
    plt.title(f"True: {true_name}\nPred: {pred_name}")
    plt.axis("off")

plt.suptitle("Test Sample Prediction")
plt.tight_layout()
plt.show()