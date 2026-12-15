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


# ==============================
# 1. 데이터 로드 및 전처리
# ==============================
df = pd.read_pickle("LSWMD3.pkl")


def resize_wafer(_image):
    return cv2.resize(_image, (28, 28), interpolation=cv2.INTER_NEAREST)


def normalize_label(_x):
    while isinstance(_x, (list, tuple, np.ndarray)):
        if len(_x) == 0:
            return None
        _x = _x[0]
    return str(_x)


df["waferMap_resized"] = df["waferMap"].apply(resize_wafer)
df["waferMap_norm"] = df["waferMap_resized"].apply(lambda _x: _x / 2.0)
df["failureTypeName"] = df["failureType"].apply(normalize_label)

# ==============================
# 희소 클래스 묶기
# ==============================
df["failureTypeName"] = df["failureTypeName"].replace(
    ["Random","Donut", "Scratch", "Near-full"],
    "Etc"
)

df = df.dropna(subset=["failureTypeName"]).reset_index(drop=True)

print("전체 데이터 수:", len(df))
print(df["failureTypeName"].value_counts())

# ==============================
# 클래스 균형 맞추기 (추가)
# ==============================

min_count = df["failureTypeName"].value_counts().min()

df = df.groupby("failureTypeName").sample(min_count, random_state=42)

print("\n균형 맞춘 데이터 분포")
print(df["failureTypeName"].value_counts())

# ==============================
# 2. 입력 / 라벨 준비
# ==============================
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

print("훈련 입력 shape:", X_train_tensor.shape)
print("테스트 입력 shape:", X_test_tensor.shape)
print("클래스 수:", len(le.classes_))
print("클래스 목록:", le.classes_)


# ==============================
# 3. Dataset / DataLoader
# ==============================
class WaferDataset(Dataset):
    def __init__(self, _wafer_maps, _labels):
        self.wafer_maps = _wafer_maps
        self.labels = _labels

    def __len__(self):
        return len(self.wafer_maps)

    def __getitem__(self, _idx):
        return self.wafer_maps[_idx], self.labels[_idx]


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
# 4. 모델 정의
# ==============================
class BasicCNN(nn.Module):
    def __init__(self, _num_classes):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, _num_classes)

    def forward(self, _x):
        _x = self.relu(self.conv1(_x))
        _x = self.pool(_x)
        _x = self.relu(self.conv2(_x))
        _x = self.pool(_x)
        _x = self.relu(self.conv3(_x))
        _x = self.pool(_x)
        _x = self.relu(self.conv4(_x))
        _x = self.pool(_x)

        _x = self.global_pool(_x)
        _x = _x.view(_x.size(0), -1)

        _x = self.fc(_x)
        return _x


class DropoutCNN(nn.Module):
    def __init__(self, _num_classes):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(128, _num_classes)

    def forward(self, _x):
        _x = self.relu(self.conv1(_x))
        _x = self.pool(_x)
        _x = self.relu(self.conv2(_x))
        _x = self.pool(_x)
        _x = self.relu(self.conv3(_x))
        _x = self.pool(_x)
        _x = self.relu(self.conv4(_x))
        _x = self.pool(_x)

        _x = self.global_pool(_x)
        _x = _x.view(_x.size(0), -1)

        _x = self.dropout(_x)

        _x = self.fc(_x)
        return _x


# ==============================
# 5. 학습 / 평가 함수
# ==============================
def train_one_epoch(_model, _loader, _criterion, _optimizer):
    _model.train()

    _running_loss = 0.0
    _correct = 0
    _total = 0

    for _images, _labels in _loader:
        _optimizer.zero_grad()

        _outputs = _model(_images)
        _loss = _criterion(_outputs, _labels)

        _loss.backward()
        _optimizer.step()

        _running_loss += _loss.item()

        _preds = torch.argmax(_outputs, dim=1)
        _correct += (_preds == _labels).sum().item()
        _total += _labels.size(0)

    _epoch_loss = _running_loss / len(_loader)
    _epoch_acc = _correct / _total

    return _epoch_loss, _epoch_acc


def evaluate(_model, _loader, _criterion):
    _model.eval()

    _running_loss = 0.0
    _correct = 0
    _total = 0

    with torch.no_grad():
        for _images, _labels in _loader:
            _outputs = _model(_images)
            _loss = _criterion(_outputs, _labels)

            _running_loss += _loss.item()

            _preds = torch.argmax(_outputs, dim=1)
            _correct += (_preds == _labels).sum().item()
            _total += _labels.size(0)

    _epoch_loss = _running_loss / len(_loader)
    _epoch_acc = _correct / _total

    return _epoch_loss, _epoch_acc


# ==============================
# 6. 모델 생성
# ==============================
num_classes = len(le.classes_)

print(num_classes)

basic_model = BasicCNN(num_classes)
dropout_model = DropoutCNN(num_classes)

criterion = nn.CrossEntropyLoss()

basic_optimizer = optim.Adam(basic_model.parameters(), lr=0.001)
dropout_optimizer = optim.Adam(dropout_model.parameters(), lr=0.001)


# ==============================
# 7. 학습 기록용 리스트
# ==============================
epochs = 20

basic_train_losses = []
basic_val_losses = []
basic_train_accs = []
basic_val_accs = []

drop_train_losses = []
drop_val_losses = []
drop_train_accs = []
drop_val_accs = []


# ==============================
# 8. 학습 진행
# ==============================
for epoch in range(epochs):
    basic_train_loss, basic_train_acc = train_one_epoch(
        basic_model,
        train_loader,
        criterion,
        basic_optimizer
    )

    basic_val_loss, basic_val_acc = evaluate(
        basic_model,
        test_loader,
        criterion
    )

    drop_train_loss, drop_train_acc = train_one_epoch(
        dropout_model,
        train_loader,
        criterion,
        dropout_optimizer
    )

    drop_val_loss, drop_val_acc = evaluate(
        dropout_model,
        test_loader,
        criterion
    )

    basic_train_losses.append(basic_train_loss)
    basic_val_losses.append(basic_val_loss)
    basic_train_accs.append(basic_train_acc)
    basic_val_accs.append(basic_val_acc)

    drop_train_losses.append(drop_train_loss)
    drop_val_losses.append(drop_val_loss)
    drop_train_accs.append(drop_train_acc)
    drop_val_accs.append(drop_val_acc)

    print(f"\nEpoch {epoch + 1}/{epochs}")
    print(
        f"BasicCNN   | "
        f"Train Loss: {basic_train_loss:.4f}, Train Acc: {basic_train_acc:.4f} | "
        f"Val Loss: {basic_val_loss:.4f}, Val Acc: {basic_val_acc:.4f}"
    )
    print(
        f"DropoutCNN | "
        f"Train Loss: {drop_train_loss:.4f}, Train Acc: {drop_train_acc:.4f} | "
        f"Val Loss: {drop_val_loss:.4f}, Val Acc: {drop_val_acc:.4f}"
    )


# ==============================
# 9. 시각화 1: Train Loss 비교
# ==============================
plt.figure(figsize=(8, 5))
plt.plot(basic_train_losses, marker="o", label="BasicCNN Train Loss")
plt.plot(drop_train_losses, marker="s", label="DropoutCNN Train Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Comparison")
plt.legend()
plt.grid(True)
plt.show()


# ==============================
# 10. 시각화 2: Validation Accuracy 비교
# ==============================
plt.figure(figsize=(8, 5))
plt.plot(basic_val_accs, marker="o", label="BasicCNN Val Accuracy")
plt.plot(drop_val_accs, marker="s", label="DropoutCNN Val Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Validation Accuracy Comparison")
plt.legend()
plt.grid(True)
plt.show()


# ==============================
# 11. 입력 샘플 1개 확인
# ==============================
sample_image = X_test_tensor[0].squeeze().numpy()
sample_label = y_test_tensor[0].item()

plt.figure(figsize=(4, 4))
plt.imshow(sample_image, cmap="gray")
plt.title(f"Sample Wafer\nTrue: {le.inverse_transform([sample_label])[0]}")
plt.axis("off")
plt.show()


# ==============================
# 12. 마지막 결과 요약
# ==============================
print("\n=== 최종 결과 요약 ===")
print(f"BasicCNN   마지막 Train Loss: {basic_train_losses[-1]:.4f}")
print(f"DropoutCNN 마지막 Train Loss: {drop_train_losses[-1]:.4f}")
print(f"BasicCNN   마지막 Val Acc   : {basic_val_accs[-1]:.4f}")
print(f"DropoutCNN 마지막 Val Acc   : {drop_val_accs[-1]:.4f}")

print("\n해석:")
print("- BasicCNN은 훈련 loss가 더 빨리 내려갈 수 있습니다.")
print("- DropoutCNN은 훈련이 약간 더 어렵게 보일 수 있습니다.")
print("- 하지만 validation 정확도에서 더 안정적일 수 있습니다.")
print("- Dropout의 목적은 훈련 성적 자랑이 아니라 과적합 억제입니다.")

# 지금은 데이터가 적어서 Drop이 효율이 더 나쁘다는것을 알 수 있다 ㅎㅎ