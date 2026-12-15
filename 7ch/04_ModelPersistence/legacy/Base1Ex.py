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
df["waferMap_norm"] = df["waferMap_resized"].apply(lambda x: x / 2.0)
df["failureTypeName"] = df["failureType"].apply(normalize_label)

# 결측 제거
df = df.dropna(subset=["failureTypeName"]).reset_index(drop=True)

# ==============================
# 1. 하위 3개 라벨을 ETC로 묶기
# ==============================
label_counts = df["failureTypeName"].value_counts()
lowest_3_labels = label_counts.tail(3).index.tolist()
etc_labels = lowest_3_labels

print("=== Original Label Counts ===")
print(label_counts)

print("\n하위 3개 라벨 -> ETC")
print(lowest_3_labels)

df["failureTypeGrouped"] = df["failureTypeName"].apply(
    lambda x: "ETC" if x in lowest_3_labels else x
)

grouped_counts = df["failureTypeGrouped"].value_counts()

print("\n=== After ETC Grouping ===")
print(grouped_counts)

# ==============================
# 2. 가장 적은 클래스 수에 맞춰 언더샘플링
# ==============================
min_count = grouped_counts.min()
print(f"\n가장 적은 클래스 개수: {min_count}")

balanced_df_list = []

for class_name in grouped_counts.index:
    class_df = df[df["failureTypeGrouped"] == class_name]
    class_df_sampled = class_df.sample(n=min_count, random_state=42)
    balanced_df_list.append(class_df_sampled)

df_balanced = pd.concat(balanced_df_list).sample(frac=1, random_state=42).reset_index(drop=True)

balanced_counts = df_balanced["failureTypeGrouped"].value_counts()

print("\n=== After Undersampling ===")
print(balanced_counts)

# ==============================
# 3. 입력 데이터 준비
# ==============================
X = np.stack(df_balanced["waferMap_norm"].values)
y = df_balanced["failureTypeGrouped"].values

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
    batch_size=128,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=128,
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
      #  self.dropout = nn.Dropout(0.5)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)

        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)

        x = self.global_pool(x)
        x = x.view(x.size(0), -1)

        #x = self.dropout(x)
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

# Loss 함수
criterion = nn.CrossEntropyLoss()

# Optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# loss 저장 리스트
train_losses = []
val_losses = []
num_epochs = 300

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

    print(
        f"Epoch {epoch + 1}/{num_epochs} | "
        f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
        f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
    )

# 모델 저장
torch.save( {
           "model_state_dict":model.state_dict(), 
           "classes": le.classes_,
           "etc_labels": etc_labels }
           ,"wafer_cnn_ori_etc_under.pth")
print("\n모델 저장 완료: wafer_cnn_ori_etc_under.pth")

# ==============================
# Loss 시각화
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
# 테스트 샘플 예측 시각화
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