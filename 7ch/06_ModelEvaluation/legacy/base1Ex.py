import torch
import torch.nn as nn

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix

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
    # 데이터 로드
    df = pd.read_pickle("LSWMD.pkl")

    # 전처리
    df["waferMap_resized"] = df["waferMap"].apply(resize_wafer)
    df["waferMap_norm"] = df["waferMap_resized"].apply(lambda x: x / 2.0)
    df["failureTypeName"] = df["failureType"].apply(normalize_label)

    df = df.dropna(subset=["failureTypeName"]).reset_index(drop=True)

    all_class_names = sorted(df["failureTypeName"].unique())

    X = np.stack(df["waferMap_norm"].values)
    y = df["failureTypeName"].values

    # 상위 4개 클래스만 사용
    top4 = pd.Series(y).value_counts().index[:4]
    df = df[df["failureTypeName"].isin(top4)].reset_index(drop=True)

    X = np.stack(df["waferMap_norm"].values)
    y = df["failureTypeName"].values

    # 정답용 LabelEncoder (상위 4개 전용)
    le_top4 = LabelEncoder()
    y_encoded_top4 = le_top4.fit_transform(y)

    # 모델 로드
    checkpoint = torch.load("wafer_cnn_ori_weighted.pth", map_location="cpu", weights_only=False)

    loaded_state = checkpoint["model_state_dict"]  #바뀜
    train_classes = checkpoint["classes"] #바뀜
    le_all = LabelEncoder() #바뀜
    le_all.classes_ = train_classes #바뀜
    y_encoded = le_all.transform(y) #바뀜

    num_classes = len(train_classes) #바뀜

    model = GoodCNN(num_classes)
    model.load_state_dict(loaded_state)
    model.eval()

    print("모델 로드 완료")
    print("상위 4개 클래스:", le_top4.classes_)

    # 전체 예측
    preds, probs = predict_all_samples(model, X)

     # ==============================
    # top4로 예측된 샘플만 confusion matrix에 반영
    # ==============================
    pred_names = [all_class_names[idx] for idx in preds if 0 <= idx <= 3]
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

    cm = confusion_matrix(
        y_valid,
        preds_valid,
        labels=np.arange(len(le_top4.classes_))
    )


    print("\nConfusion Matrix:")
    print(cm)

    # ==============================
    # 시각화 1: Confusion Matrix
    # ==============================
    plt.figure(figsize=(7, 7))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()

    plt.xticks(range(len(le_top4.classes_)), le_top4.classes_, rotation=45, ha="right")
    plt.yticks(range(len(le_top4.classes_)), le_top4.classes_)

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()

    # ==============================
    # 시각화 2: 클래스별 샘플 수
    # ==============================
    class_counts = pd.Series(y).value_counts()

    plt.figure(figsize=(8, 4))
    plt.bar(class_counts.index, class_counts.values)
    plt.title("Sample Count by Class")
    plt.xlabel("Class Name")
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.show()