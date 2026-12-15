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
# 3. 단일 샘플 예측 함수
# ==============================
def predict_one_sample(model, wafer_array):
    wafer_tensor = torch.tensor(
        wafer_array,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        logits = model(wafer_tensor)
        probs = torch.softmax(logits, dim=1)

    pred_index = torch.argmax(probs, dim=1).item()
    return pred_index, probs[0].numpy()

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

    # 전체 클래스 기준 인코더
    le = LabelEncoder()
    le.fit(y)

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

    print("예측 전용 모델 로드 완료")

    sample_index = 28

    wafer = X[sample_index]
    true_name = y[sample_index]

    pred_index, prob_values = predict_one_sample(model, wafer)
    pred_name = le.classes_[pred_index]

    print("\n샘플 번호:", sample_index)
    print("실제 정답:", true_name)
    print("예측 이름:", pred_name)
    print("클래스별 확률:")
    print(prob_values)

    # ==============================
    # 시각화 1: 샘플 이미지
    # ==============================
    plt.figure(figsize=(4, 4))
    plt.imshow(wafer, cmap="gray")
    plt.title(f"True: {true_name}\nPred: {pred_name}")
    plt.axis("off")
    plt.show()

    # ==============================
    # 시각화 2: 전체 클래스 확률 분포
    # ==============================
    class_names = le_all.classes_

    plt.figure(figsize=(10, 5))
    plt.bar(range(len(class_names)), prob_values)
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    plt.xlabel("Class Name")
    plt.ylabel("Probability")
    plt.title("Softmax Probability Distribution")
    plt.ylim(0, 1)
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.show()

    # ==============================
    # 시각화 3: 상위 5개 확률만 따로 보기
    # ==============================
    top5_indices = np.argsort(prob_values)[::-1][:5]
    top5_names = class_names[top5_indices]
    top5_probs = prob_values[top5_indices]

    plt.figure(figsize=(8, 4))
    plt.bar(top5_names, top5_probs)
    plt.xlabel("Top 5 Class")
    plt.ylabel("Probability")
    plt.title("Top 5 Softmax Probabilities")
    plt.ylim(0, 1)
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.show()