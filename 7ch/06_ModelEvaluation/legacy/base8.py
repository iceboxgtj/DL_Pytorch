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

    X = np.stack(df["waferMap_norm"].values)
    y = df["failureTypeName"].values

    #checkpoint = torch.load("wafer_cnn_ori.pth", map_location="cpu", weights_only=False)
    checkpoint = torch.load("wafer_cnn_ori_weighted.pth", map_location="cpu", weights_only=False)
    

    loaded_state = checkpoint["model_state_dict"]
    train_classes = checkpoint["classes"]

    le_all = LabelEncoder()
    le_all.classes_ = train_classes
    y_encoded = le_all.transform(y)
    num_classes = len(train_classes)
    model = GoodCNN(num_classes)
    model.load_state_dict(loaded_state)
    model.eval()

    preds, probs = predict_all_samples(model, X)

    wrong_indices = np.where(preds != y_encoded)[0]

    print("전체 샘플 수:", len(X))
    print("오분류 샘플 수:", len(wrong_indices))

    if len(wrong_indices) == 0:
        print("모든 샘플을 맞췄습니다.")
    else:
        # 첫 번째 오분류 샘플
        idx = wrong_indices[0]

        wafer = X[idx]
        true_label = le_all.classes_[y_encoded[idx]]
        pred_label = le_all.classes_[preds[idx]]
        confidence = probs[idx][preds[idx]]

        print("\n첫 번째 오분류 샘플 인덱스:", idx)
        print("실제 정답:", true_label)
        print("모델 예측:", pred_label)
        print("예측 confidence:", confidence)

        # ==============================
        # 시각화 1: 첫 번째 오분류 샘플 보기
        # ==============================
        plt.figure(figsize=(4, 4))
        plt.imshow(wafer, cmap="gray")
        plt.title(f"True: {true_label}\nPred: {pred_label}")
        plt.axis("off")
        plt.show()

        # ==============================
        # 시각화 2: 해당 샘플의 확률 분포 보기
        # ==============================
        plt.figure(figsize=(10, 4))
        plt.bar(le_all.classes_, probs[idx])
        plt.xticks(rotation=45, ha="right")
        plt.xlabel("Class Name")
        plt.ylabel("Probability")
        plt.title("Probability Distribution of Wrong Sample")
        plt.ylim(0, 1)
        plt.grid(True, axis="y")
        plt.tight_layout()
        plt.show()

        # ==============================
        # 시각화 3: 오분류 샘플 9개 한 번에 보기
        # ==============================
        show_count = min(9, len(wrong_indices))

        plt.figure(figsize=(10, 10))
        for i in range(show_count):
            idx = wrong_indices[i]
            wafer = X[idx]
            true_label = le_all.classes_[y_encoded[idx]]
            pred_label = le_all.classes_[preds[idx]]

            plt.subplot(3, 3, i + 1)
            plt.imshow(wafer, cmap="gray")
            plt.title(f"T:{true_label}\nP:{pred_label}", fontsize=9)
            plt.axis("off")

        plt.suptitle("Wrong Samples")
        plt.tight_layout()
        plt.show()