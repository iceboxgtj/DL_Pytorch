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

# 데이터 준비
X = np.stack(df["waferMap_norm"].values)
y = df["failureTypeName"].values

le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
y_tensor = torch.tensor(y_encoded, dtype=torch.long)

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
        self.fc = nn.Linear(32, len(le.classes_))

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

# ==============================
# Training code section
# ==============================
print("\n[Training Code Section]")

model = GoodCNN(len(le.classes_))
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("1. Create model")
print("2. Create loss function")
print("3. Create optimizer")
print("4. Training loop with epochs goes here")
print("5. Save trained model with torch.save()")

# Actual training is skipped here
# torch.save(model.state_dict(), "wafer_cnn.pth")

# ==============================
# Inference code section
# ==============================
print("\n[Inference Code Section]")

loaded_state = torch.load("wafer_cnn.pth", map_location="cpu")
loaded_model = GoodCNN(len(le.classes_))
loaded_model.load_state_dict(loaded_state)
loaded_model.eval()

sample_index = 28
sample_wafer = X[sample_index]
true_name = y[sample_index]

sample_tensor = torch.tensor(sample_wafer, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

with torch.no_grad():
    logits = loaded_model(sample_tensor)
    probs = torch.softmax(logits, dim=1)
    pred_index = torch.argmax(probs, dim=1).item()

pred_name = le.inverse_transform([pred_index])[0]

print("True label:", true_name)
print("Predicted label:", pred_name)

# ==============================
# Visualization 1: Training vs Inference flow
# ==============================
steps = [
    "Prepare training data",
    "Create model",
    "Compute loss",
    "Backpropagation",
    "Update weights",
    "Save model",
    "Load model",
    "Input new sample",
    "Output prediction"
]

y_pos = list(range(len(steps), 0, -1))

plt.figure(figsize=(8, 6))
plt.plot([1] * len(steps), y_pos, marker="o")

for i, step in enumerate(steps):
    plt.text(1.03, y_pos[i], step, va="center")

plt.xlim(0.9, 1.8)
plt.ylim(0.5, len(steps) + 0.5)
plt.xticks([])
plt.yticks([])
plt.title("Training Code vs Inference Code Flow")
plt.grid(True, axis="y")
plt.show()

# ==============================
# Visualization 2: Actual prediction result
# ==============================
plt.figure(figsize=(4, 4))
plt.imshow(sample_wafer, cmap="gray")
plt.title(f"True: {true_name}\nPred: {pred_name}")
plt.axis("off")
plt.show()