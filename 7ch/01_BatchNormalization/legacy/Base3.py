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
# BasicCNN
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
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.flatten(x)
        x = self.fc(x)
        return x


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
# 학습 함수
# ==============================
def train_model(model, train_loader, epochs=10, lr=0.001):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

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

    return loss_history


# ==============================
# 모델 생성
# ==============================
num_classes = len(le.classes_)

basic_model = BasicCNN(num_classes=num_classes)
bn_model = BatchNormCNN(num_classes=num_classes)


# ==============================
# BasicCNN 학습
# ==============================
print("=== BasicCNN 학습 시작 ===")
basic_loss_history = train_model(
    basic_model,
    train_loader,
    epochs=10,
    lr=0.001
)

print()


# ==============================
# BatchNormCNN 학습
# ==============================
print("=== BatchNormCNN 학습 시작 ===")
bn_loss_history = train_model(
    bn_model,
    train_loader,
    epochs=10,
    lr=0.001
)

print()


# ==============================
# Loss 곡선 비교
# ==============================
epochs_range = range(1, len(basic_loss_history) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs_range, basic_loss_history, marker="o", label="BasicCNN")
plt.plot(epochs_range, bn_loss_history, marker="s", label="BatchNormCNN")
plt.title("BasicCNN vs BatchNormCNN Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.xticks(list(epochs_range))
plt.legend()
plt.grid(True)
plt.show()


# ==============================
# 최종 loss 출력
# ==============================
print("=== 최종 Loss 비교 ===")
print(f"BasicCNN 마지막 Loss: {basic_loss_history[-1]:.4f}")
print(f"BatchNormCNN 마지막 Loss: {bn_loss_history[-1]:.4f}")