import torch
import torch.nn as nn

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import precision_recall_fscore_support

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
# 3. 전체 예측 함수
# ==============================
def predict_all_samples(model, X):
    X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(1)

    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1).numpy()

    return preds, probs.numpy()

# ==============================
# 4. 메인 실행부
# ==============================
if __name__ == "__main__":
    df = pd.read_pickle("LSWMD.pkl")

    df["waferMap_resized"] = df["waferMap"].apply(resize_wafer)
    df["waferMap_norm"] = df["waferMap_resized"].apply(lambda x: x / 2.0)
    df["failureTypeName"] = df["failureType"].apply(normalize_label)
    df = df.dropna(subset=["failureTypeName"]).reset_index(drop=True)

    all_class_names = sorted(df["failureTypeName"].unique())

    top4 = pd.Series(df["failureTypeName"]).value_counts().index[:4]
    df = df[df["failureTypeName"].isin(top4)].reset_index(drop=True)

    X = np.stack(df["waferMap_norm"].values)
    y = df["failureTypeName"].values

    le_top4 = LabelEncoder()
    y_encoded = le_top4.fit_transform(y)

    loaded_state = torch.load("wafer_cnn.pth", map_location="cpu")
    num_classes = loaded_state["fc.bias"].shape[0]

    model = GoodCNN(num_classes)
    model.load_state_dict(loaded_state)
    model.eval()

    preds, probs = predict_all_samples(model, X)

    pred_names = [all_class_names[idx] for idx in preds]

    preds_top4 = []
    for name in pred_names:
        if name in le_top4.classes_:
            preds_top4.append(le_top4.transform([name])[0])
        else:
            preds_top4.append(-1)

    preds_top4 = np.array(preds_top4)

    valid_mask = preds_top4 != -1
    y_valid = y_encoded[valid_mask]
    preds_valid = preds_top4[valid_mask]

    precision, recall, f1, support = precision_recall_fscore_support(
        y_valid,
        preds_valid,
        labels=np.arange(len(le_top4.classes_)),
        zero_division=0
    )

    print("상위 4개 클래스:", le_top4.classes_)
    print("top4 밖 클래스로 예측된 개수:", np.sum(~valid_mask))

    print("\nPrecision / Recall / F1 Score")
    for i, class_name in enumerate(le_top4.classes_):
        print(f"{class_name}")
        print(f"  Precision: {precision[i]:.4f}")
        print(f"  Recall   : {recall[i]:.4f}")
        print(f"  F1 Score : {f1[i]:.4f}")
        print(f"  Support  : {support[i]}")

    # ==============================
    # 시각화 1: 클래스별 Precision / Recall / F1
    # ==============================
    x = np.arange(len(le_top4.classes_))
    width = 0.25

    plt.figure(figsize=(10, 5))
    plt.bar(x - width, precision, width=width, label="Precision")
    plt.bar(x, recall, width=width, label="Recall")
    plt.bar(x + width, f1, width=width, label="F1 Score")

    plt.xticks(x, le_top4.classes_, rotation=45, ha="right")
    plt.ylim(0, 1)
    plt.xlabel("Class Name")
    plt.ylabel("Score")
    plt.title("Precision / Recall / F1 Score by Class")
    plt.grid(True, axis="y")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # ==============================
    # 시각화 2: support(실제 샘플 수)
    # ==============================
    plt.figure(figsize=(8, 4))
    plt.bar(le_top4.classes_, support)
    plt.xlabel("Class Name")
    plt.ylabel("Sample Count")
    plt.title("Support by Class")
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.show()