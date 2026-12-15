from pathlib import Path
import os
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

# 데이터 로드
# 저장소 최상위 공통 데이터 (신뢰할 수 있는 PKL만 사용)
data_path = Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl"
if not data_path.is_file():
    raise FileNotFoundError(f"공통 데이터 파일을 복사하세요: {data_path}")
torch.manual_seed(42)
torch.set_num_threads(min(4, torch.get_num_threads()))
df = pd.read_pickle(data_path)

# 웨이퍼 맵 크기 통일
def resize_wafer(image):
    return cv2.resize(image, (28, 28), interpolation=cv2.INTER_NEAREST)

# 라벨 정리
def normalize_label(x):
    while isinstance(x, (list, tuple, np.ndarray)):
        if len(x) == 0:
            return None
        x = x[0]
    if pd.isna(x):
        return None
    return str(x)

# 전처리 적용
df["waferMap_resized"] = df["waferMap"].apply(resize_wafer)
df["waferMap_norm"] = df["waferMap_resized"].apply(lambda x: x.astype(np.float32) / 2.0)
df["failureTypeName"] = df["failureType"].apply(normalize_label)

# 결측 제거
df = df.dropna(subset=["failureTypeName"]).reset_index(drop=True)

# 입력 데이터 준비
X = np.stack(df["waferMap_norm"].values)

# 문자열 라벨 준비
y = df["failureTypeName"].values

le = LabelEncoder()
y_encoded = le.fit_transform(y)

# train / val 분리
X_train, X_val, y_train_raw, y_val_raw = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# 같은 라벨 매핑 적용
y_train = le.transform(y_train_raw)
y_val = le.transform(y_val_raw)

# numpy -> tensor 변환
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32)

# CNN 입력 형태로 채널 차원 추가
X_train_tensor = X_train_tensor.unsqueeze(1)
X_val_tensor = X_val_tensor.unsqueeze(1)

# 라벨 tensor 변환
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
y_val_tensor = torch.tensor(y_val, dtype=torch.long)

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
val_dataset = WaferDataset(X_val_tensor, y_val_tensor)

# DataLoader 생성
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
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

        self.fc = nn.Linear(32 * 7 * 7, num_classes)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)

        x = self.relu(self.conv2(x))
        x = self.pool(x)

        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

num_classes = len(le.classes_)
model = GoodCNN(num_classes)

# 배치 하나만 꺼내서 에러 확인
images, labels = next(iter(train_loader))

print("입력 shape:", images.shape)

try:
    outputs = model(images)
    print("출력 shape:", outputs.shape)
except Exception as e:
    print("\n에러 발생!")
    print(type(e).__name__ + ":", e)

# Loss 함수
#criterion = nn.CrossEntropyLoss()

from sklearn.utils.class_weight import compute_class_weight
classes = np.unique(y_train)

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = torch.tensor(class_weights, dtype=torch.float32)
criterion = nn.CrossEntropyLoss(weight=class_weights)

# Optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# loss 저장 리스트
train_losses = []
val_losses = []
num_epochs = int(os.environ.get("DL_EPOCHS", "10"))

for epoch in range(num_epochs):

    running_loss = 0.0

    running_loss_weight = 0.0
    train_correct = 0
    train_total = 0

    model.train()

    for images, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        batch_weight = labels.numel() if criterion.weight is None else criterion.weight[labels].sum().item()

        running_loss += loss.item() * batch_weight

        running_loss_weight += batch_weight

        preds = torch.argmax(outputs, dim=1)

        train_correct += (preds == labels).sum().item()
        train_total += labels.size(0)

    train_loss = running_loss / running_loss_weight
    train_acc = train_correct / train_total

    train_losses.append(train_loss)

    model.eval()

    val_running_loss = 0.0

    val_running_loss_weight = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_weight = labels.numel() if criterion.weight is None else criterion.weight[labels].sum().item()

            val_running_loss += loss.item() * batch_weight

            val_running_loss_weight += batch_weight

            preds = torch.argmax(outputs, dim=1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

    val_loss = val_running_loss / val_running_loss_weight
    val_acc = val_correct / val_total

    val_losses.append(val_loss)

    print(
        f"Epoch {epoch + 1}/{num_epochs} | "
        f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
        f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
    )

from sklearn.metrics import confusion_matrix
import numpy as np
# =========================
# Validation 데이터 전체 예측
# =========================

model.eval()

y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in val_loader:

        outputs = model(images)

        preds = torch.argmax(outputs, dim=1)

        y_true.extend(labels.numpy())
        y_pred.extend(preds.numpy())

# =========================
# Confusion Matrix 계산
# =========================

cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))

print("Confusion Matrix:")
print(cm)        

# =========================
# Confusion Matrix 시각화
# =========================

plt.figure(figsize=(8,6))

plt.imshow(cm, cmap="Blues")
plt.colorbar()

plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")

# 클래스 이름 표시
classes = le.classes_

plt.xticks(np.arange(len(classes)), classes, rotation=45)
plt.yticks(np.arange(len(classes)), classes)

# 숫자 표시
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j],
                 ha="center",
                 va="center",
                 color="black")

plt.tight_layout()
plt.show()
