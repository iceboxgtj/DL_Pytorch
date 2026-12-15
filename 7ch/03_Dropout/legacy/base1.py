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

# 입력 데이터 준비
X = np.stack(df["waferMap_norm"].values)

# 문자열 라벨 준비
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

    def forward(self, x, debug=False):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)

        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)

        x = self.global_pool(x)
        x = x.view(x.size(0), -1)

        before_dropout = x.clone()
        x = self.dropout(x)
        after_dropout = x.clone()

        x = self.fc(x)

        if debug:
            return x, before_dropout, after_dropout

        return x

num_classes = len(le.classes_)
model = GoodCNN(num_classes)

# 배치 하나만 꺼내서 shape 확인
images, labels = next(iter(train_loader))

print("입력 shape:", images.shape)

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

# loss / accuracy 저장 리스트
train_losses = []
val_losses = []
train_accs = []
val_accs = []

num_epochs = 10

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

    # 검증 모드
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

# ==============================
# 시각화 1: Loss / Accuracy
# ==============================
plt.figure(figsize=(10, 4))
plt.plot(train_losses, marker='o', label='Train Loss')
plt.plot(val_losses, marker='s', label='Validation Loss')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(train_accs, marker='o', label='Train Accuracy')
plt.plot(val_accs, marker='s', label='Validation Accuracy')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.grid(True)
plt.show()

# ==============================
# 시각화 2: 같은 입력 1장을 train 모드에서 여러 번 통과
# Dropout 때문에 결과가 달라지는지 확인
# ==============================
sample_image = X_test_tensor[0].unsqueeze(0)
sample_label = y_test_tensor[0].item()

train_changed_counts = []
train_zero_counts = []
train_preds = []

model.train()
with torch.no_grad():
    for i in range(5):
        logits, before_dropout, after_dropout = model(sample_image, debug=True)

        changed_count = (before_dropout != after_dropout).sum().item()
        zero_count = (after_dropout == 0).sum().item()
        pred = torch.argmax(logits, dim=1).item()

        train_changed_counts.append(changed_count)
        train_zero_counts.append(zero_count)
        train_preds.append(pred)

print("\n=== train() 모드에서 같은 입력 반복 통과 ===")
print("정답 라벨:", le.inverse_transform([sample_label])[0])
for i in range(5):
    print(
        f"{i + 1}회차 | "
        f"예측: {le.inverse_transform([train_preds[i]])[0]} | "
        f"변경된 값 개수: {train_changed_counts[i]} | "
        f"0이 된 값 개수: {train_zero_counts[i]}"
    )

plt.figure(figsize=(10, 4))
plt.bar(range(1, 6), train_changed_counts)
plt.xlabel("Repeat")
plt.ylabel("Changed Feature Count")
plt.title("train() mode: Dropout changes features every forward")
plt.grid(True, axis='y')
plt.show()

plt.figure(figsize=(10, 4))
plt.bar(range(1, 6), train_zero_counts)
plt.xlabel("Repeat")
plt.ylabel("Zero Count After Dropout")
plt.title("train() mode: Number of zeroed features")
plt.grid(True, axis='y')
plt.show()

# ==============================
# 시각화 3: 같은 입력 1장을 eval 모드에서 여러 번 통과
# Dropout이 꺼져서 결과가 고정되는지 확인
# ==============================
eval_changed_counts = []
eval_zero_counts = []
eval_preds = []

model.eval()
with torch.no_grad():
    for i in range(5):
        logits, before_dropout, after_dropout = model(sample_image, debug=True)

        changed_count = (before_dropout != after_dropout).sum().item()
        zero_count = (after_dropout == 0).sum().item()
        pred = torch.argmax(logits, dim=1).item()

        eval_changed_counts.append(changed_count)
        eval_zero_counts.append(zero_count)
        eval_preds.append(pred)

print("\n=== eval() 모드에서 같은 입력 반복 통과 ===")
print("정답 라벨:", le.inverse_transform([sample_label])[0])
for i in range(5):
    print(
        f"{i + 1}회차 | "
        f"예측: {le.inverse_transform([eval_preds[i]])[0]} | "
        f"변경된 값 개수: {eval_changed_counts[i]} | "
        f"0이 된 값 개수: {eval_zero_counts[i]}"
    )

plt.figure(figsize=(10, 4))
plt.bar(range(1, 6), eval_changed_counts)
plt.xlabel("Repeat")
plt.ylabel("Changed Feature Count")
plt.title("eval() mode: Dropout is OFF")
plt.grid(True, axis='y')
plt.show()

# ==============================
# 시각화 4: Dropout 전 / 후 feature 벡터 비교
# shape는 그대로고 값만 바뀐다는 점 확인
# ==============================
model.train()
with torch.no_grad():
    logits, before_dropout, after_dropout = model(sample_image, debug=True)

before_np = before_dropout.squeeze(0).numpy()
after_np = after_dropout.squeeze(0).numpy()

print("\nDropout 전 shape:", before_dropout.shape)
print("Dropout 후 shape:", after_dropout.shape)

plt.figure(figsize=(12, 4))
plt.plot(before_np, marker='o', label='Before Dropout')
plt.plot(after_np, marker='s', label='After Dropout')
plt.xlabel("Feature Index")
plt.ylabel("Value")
plt.title("Feature values before and after Dropout")
plt.legend()
plt.grid(True)
plt.show()

#추가

sample_image = X_test_tensor[0].unsqueeze(0)

dropout_masks = []

model.train()
with torch.no_grad():
    for i in range(5):
        logits, before_dropout, after_dropout = model(sample_image, debug=True)

        # before 값이 0이 아닌데 after가 0이면 dropout에 의해 꺼진 것
        # after가 0이 아니면 살아남은 것
        mask = (after_dropout != 0).float().cpu().numpy().squeeze(0)
        dropout_masks.append(mask)

dropout_masks = np.array(dropout_masks)

plt.figure(figsize=(12, 3))
plt.imshow(dropout_masks, cmap="Blues", aspect="auto")
plt.colorbar(label="Alive(1) / Dropped(0)")
plt.xlabel("Feature Index")
plt.ylabel("Repeat")
plt.yticks(range(5), [f"{i+1}" for i in range(5)])
plt.title("Dropout Mask Heatmap (train mode)")
plt.show()

# ==============================
# 시각화 5: 입력 웨이퍼 샘플 표시
# ==============================
sample_img_np = sample_image.squeeze().numpy()

plt.figure(figsize=(4, 4))
plt.imshow(sample_img_np, cmap="gray")
plt.title(
    f"Sample Wafer\nTrue: {le.inverse_transform([sample_label])[0]}"
)
plt.axis("off")
plt.show()

