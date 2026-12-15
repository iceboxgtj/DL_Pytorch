from torch.utils.data import Dataset, DataLoader

import torch
import torch.nn as nn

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

# 입력/라벨 준비
X = np.stack(df["waferMap_norm"].values)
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

# 저장된 모델 로드
loaded_state = torch.load("wafer_cnn.pth", map_location="cpu")
num_classes = loaded_state["fc.bias"].shape[0]

loaded_model = GoodCNN(num_classes)
loaded_model.load_state_dict(loaded_state)
loaded_model.eval()

print("저장된 모델 다시 로드 완료")

def predict_one_sample(model, wafer_array, label_encoder):
    wafer_tensor = torch.tensor(
        wafer_array,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        logits = model(wafer_tensor)
        probs = torch.softmax(logits, dim=1)
        pred_index = torch.argmax(probs, dim=1).item()

    pred_name = label_encoder.inverse_transform([pred_index])[0]
    return pred_index, pred_name, probs[0].numpy()

# ==============================
# 예제 5. 여러 샘플 중 1개씩 골라 예측하기
# ==============================
sample_indices = [0, 28, 100, 500, 1000, 1500]

results = []

for idx in sample_indices:
    wafer = X[idx]
    true_name = y[idx]

    pred_index, pred_name, prob_values = predict_one_sample(
        loaded_model,
        wafer,
        le
    )

    results.append((idx, true_name, pred_name, np.max(prob_values)))

    print(f"샘플 번호: {idx}")
    print(f"실제 정답: {true_name}")
    print(f"예측 결과: {pred_name}")
    print(f"최대 확률: {np.max(prob_values):.4f}")
    print("-" * 40)

# ==============================
# 시각화 1: 여러 샘플 이미지 한 화면에 보기
# ==============================
plt.figure(figsize=(14, 8))

for i, idx in enumerate(sample_indices):
    wafer = X[idx]
    true_name = y[idx]

    pred_index, pred_name, prob_values = predict_one_sample(
        loaded_model,
        wafer,
        le
    )

    plt.subplot(2, 3, i + 1)
    plt.imshow(wafer, cmap="gray")
    plt.title(f"idx={idx}\nT:{true_name}\nP:{pred_name}")
    plt.axis("off")

plt.tight_layout()
plt.show()

# ==============================
# 시각화 2: 정답/예측 비교 표 느낌의 그래프
# ==============================
sample_labels = [str(r[0]) for r in results]
confidence_values = [r[3] for r in results]
pred_labels = [r[2] for r in results]

plt.figure(figsize=(10, 5))
bars = plt.bar(sample_labels, confidence_values)

for i, bar in enumerate(bars):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.02,
        pred_labels[i],
        ha="center",
        va="bottom",
        rotation=45
    )

plt.xlabel("Sample Index")
plt.ylabel("Max Probability")
plt.title("Prediction Confidence for Selected Samples")
plt.ylim(0, 1.1)
plt.grid(True, axis="y")
plt.tight_layout()
plt.show()