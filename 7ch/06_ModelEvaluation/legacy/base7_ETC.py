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

    label_counts = df["failureTypeName"].value_counts()
    lowest_3_labels = label_counts.tail(3).index.tolist()

    df["failureTypeGrouped"] = df["failureTypeName"].apply(
        lambda x: "ETC" if x in lowest_3_labels else x
    )

    X = np.stack(df["waferMap_norm"].values)
    y = df["failureTypeGrouped"].values

    checkpoint = torch.load("wafer_cnn_ori_etc_under.pth", map_location="cpu")

    loaded_state = checkpoint["model_state_dict"]
    train_classes = checkpoint["classes"]
    etc_labels = checkpoint["etc_labels"]

    print("저장된 classes:", train_classes)
    print("저장된 etc_labels:", etc_labels)

    # ==============================
    # 학습 때와 동일하게 ETC 그룹핑
    # ==============================
    df["failureTypeGrouped"] = df["failureTypeName"].apply(
        lambda x: "ETC" if x in etc_labels else x
    )

    X = np.stack(df["waferMap_norm"].values)
    y = df["failureTypeGrouped"].values

    # ==============================
    # 학습 때와 동일한 LabelEncoder 복원
    # ==============================
    le_all = LabelEncoder()
    le_all.classes_ = train_classes

    y_encoded = le_all.transform(y)

    # ==============================
    # 모델 복원
    # ==============================
    num_classes = len(train_classes)


    model = GoodCNN(num_classes)
    model.load_state_dict(loaded_state)
    model.eval()

    preds, probs = predict_all_samples(model, X)

    max_probs = np.max(probs, axis=1)
    correct_mask = preds == y_encoded
    wrong_mask = preds != y_encoded

    print("전체 샘플 수:", len(X))
    print("정답 샘플 수:", np.sum(correct_mask))
    print("오답 샘플 수:", np.sum(wrong_mask))
    print("평균 confidence:", max_probs.mean())
    print("정답 샘플 평균 confidence:", max_probs[correct_mask].mean())
    if np.sum(wrong_mask) > 0:
        print("오답 샘플 평균 confidence:", max_probs[wrong_mask].mean())

    # ==============================
    # 시각화 1: 전체 confidence 히스토그램
    # ==============================
    plt.figure(figsize=(8, 4))
    plt.hist(max_probs, bins=20)
    plt.xlabel("Max Probability")
    plt.ylabel("Count")
    plt.title("Confidence Distribution of All Samples")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ==============================
    # 시각화 2: 정답 / 오답 confidence 비교
    # ==============================
    plt.figure(figsize=(8, 4))
    plt.hist(max_probs[correct_mask], bins=20, alpha=0.7, label="Correct")
    if np.sum(wrong_mask) > 0:
        plt.hist(max_probs[wrong_mask], bins=20, alpha=0.7, label="Wrong")

    plt.xlabel("Max Probability")
    plt.ylabel("Count")
    plt.title("Confidence Distribution: Correct vs Wrong")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ==============================
    # 시각화 3: confidence 내림차순 정렬
    # ==============================
    sorted_conf = np.sort(max_probs)[::-1]

    plt.figure(figsize=(10, 4))
    plt.plot(sorted_conf)
    plt.xlabel("Sample Rank")
    plt.ylabel("Max Probability")
    plt.title("Confidence Sorted in Descending Order")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    print(le_all.classes_)