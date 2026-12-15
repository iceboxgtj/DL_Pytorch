import torch
import torch.nn as nn

from sklearn.preprocessing import LabelEncoder

import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt

# ==============================
# 1. 전처리 함수
# ==============================
def resize_wafer(image):
    return cv2.resize(image, (28, 28), interpolation=cv2.INTER_NEAREST)

def normalize_label(x):
    while isinstance(x, (list, tuple, np.ndarray)):
        if len(x) == 0:
            return None
        x = x[0]
    return str(x)

# ==============================
# 2. 모델 정의
# ==============================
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
# 3. 단일 샘플 Top-k 예측 함수
# ==============================
def predict_topk(model, wafer_array, k=3):
    wafer_tensor = torch.tensor(
        wafer_array,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        logits = model(wafer_tensor)
        probs = torch.softmax(logits, dim=1)

        topk = torch.topk(probs, k=k, dim=1)
        top_indices = topk.indices.squeeze(0).numpy()
        top_values = topk.values.squeeze(0).numpy()

    return top_indices, top_values, probs[0].numpy()

# ==============================
# 4. 메인 실행부
# ==============================
if __name__ == "__main__":
    df = pd.read_pickle("LSWMD.pkl")

    df["waferMap_resized"] = df["waferMap"].apply(resize_wafer)
    df["waferMap_norm"] = df["waferMap_resized"].apply(lambda x: x / 2.0)
    df["failureTypeName"] = df["failureType"].apply(normalize_label)
    df = df.dropna(subset=["failureTypeName"]).reset_index(drop=True)

    X = np.stack(df["waferMap_norm"].values)
    y = df["failureTypeName"].values

    le_all = LabelEncoder()
    le_all.fit(y)

    loaded_state = torch.load("wafer_cnn.pth", map_location="cpu")
    num_classes = loaded_state["fc.bias"].shape[0]

    model = GoodCNN(num_classes)
    model.load_state_dict(loaded_state)
    model.eval()

    print("예측 전용 모델 로드 완료")

    sample_index = 28

    wafer = X[sample_index]
    true_name = y[sample_index]

    top_indices, top_values, all_probs = predict_topk(model, wafer, k=3)
    top_names = le_all.classes_[top_indices]

    print("\n샘플 번호:", sample_index)
    print("실제 정답:", true_name)

    for rank in range(len(top_names)):
        print(f"Top-{rank + 1}: {top_names[rank]} ({top_values[rank]:.4f})")

    # ==============================
    # 시각화 1: 샘플 이미지
    # ==============================
    plt.figure(figsize=(4, 4))
    plt.imshow(wafer, cmap="gray")
    plt.title(f"True: {true_name}")
    plt.axis("off")
    plt.show()

    # ==============================
    # 시각화 2: Top-3 확률 막대그래프
    # ==============================
    plt.figure(figsize=(7, 4))
    plt.bar(top_names, top_values)
    plt.xlabel("Top-3 Predicted Class")
    plt.ylabel("Probability")
    plt.title("Top-3 Prediction")
    plt.ylim(0, 1)
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.show()

    # ==============================
    # 시각화 3: 전체 확률 분포 + Top-3 강조
    # ==============================
    class_names = le_all.classes_
    x = np.arange(len(class_names))

    plt.figure(figsize=(10, 5))
    bars = plt.bar(x, all_probs)
    for idx in top_indices:
        bars[idx].set_hatch("//")

    plt.xticks(x, class_names, rotation=45, ha="right")
    plt.xlabel("Class Name")
    plt.ylabel("Probability")
    plt.title("Full Probability Distribution with Top-3 Highlighted")
    plt.ylim(0, 1)
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.show()