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



# ==============================
# 저장된 모델 다시 불러오기
# ==============================

loaded_state = torch.load("wafer_cnn.pth", map_location="cpu")
num_classes = loaded_state["fc.bias"].shape[0]

loaded_model = GoodCNN(num_classes)
loaded_model.load_state_dict(loaded_state)
loaded_model.eval()

print("\n저장된 모델 다시 로드 완료")

# ==============================
# 예제 5. 더미 입력으로 예측하기
# ==============================
# 더미 웨이퍼 1장 생성
dummy_wafer = np.random.rand(28, 28).astype(np.float32)

# CNN 입력 형태로 변환: (1, 1, 28, 28)
dummy_tensor = torch.tensor(dummy_wafer, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

print("\n더미 입력 shape:", dummy_tensor.shape)

# 저장된 모델로 예측
loaded_model.eval()

with torch.no_grad():
    dummy_output = loaded_model(dummy_tensor)
    dummy_probs = torch.softmax(dummy_output, dim=1)
    dummy_pred = torch.argmax(dummy_probs, dim=1).item()

pred_name = le.inverse_transform([dummy_pred])[0]

print("더미 입력 예측 클래스 번호:", dummy_pred)
print("더미 입력 예측 클래스 이름:", pred_name)
print("클래스별 확률:")
print(dummy_probs.numpy())

# ==============================
# 시각화 1: 더미 입력 이미지
# ==============================
plt.figure(figsize=(4, 4))
plt.imshow(dummy_wafer, cmap="gray")
plt.title(f"Dummy Wafer Input\nPred: {pred_name}")
plt.axis("off")
plt.show()

# ==============================
# 시각화 2: 클래스별 예측 확률
# ==============================
class_names = le.classes_
prob_values = dummy_probs[0].numpy()

plt.figure(figsize=(10, 5))
plt.bar(range(len(class_names)), prob_values)
plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
plt.xlabel("Class Name")
plt.ylabel("Probability")
plt.title("Prediction Probability for Dummy Input")
plt.ylim(0, 1)
plt.grid(True, axis="y")
plt.tight_layout()
plt.show()