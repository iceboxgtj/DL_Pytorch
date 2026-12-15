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

# 입력 데이터 준비
X = np.stack(df["waferMap_norm"].values)
y = df["failureTypeName"].values

# 라벨 인코딩
#le = LabelEncoder() #바뀜
#y_encoded = le.fit_transform(y) #바뀜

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

# 저장된 모델에서 클래스 수 자동 확인
#loaded_state = torch.load("wafer_cnn.pth", map_location="cpu")
checkpoint = torch.load("wafer_cnn_ori_weighted.pth", map_location="cpu", weights_only=False)

loaded_state = checkpoint["model_state_dict"]  #바뀜
train_classes = checkpoint["classes"] #바뀜
le_all = LabelEncoder() #바뀜
le_all.classes_ = train_classes #바뀜
y_encoded = le_all.transform(y) #바뀜

num_classes = len(train_classes) #바뀜


# 모델 로드
loaded_model = GoodCNN(num_classes)
loaded_model.load_state_dict(loaded_state)
loaded_model.eval()



print("저장된 모델 다시 로드 완료")

# ==============================
# 예제 3. 클래스별 점수 벡터 전체 확인
# ==============================
sample_index = 28

real_wafer = X[sample_index]
true_name = y[sample_index]

real_tensor = torch.tensor(real_wafer, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

with torch.no_grad():
    logits = loaded_model(real_tensor)
    probs = torch.softmax(logits, dim=1)
    pred = torch.argmax(probs, dim=1).item()

pred_name = le_all.inverse_transform([pred])[0] #바뀜

class_names = le_all.classes_ #바뀜
logit_values = logits[0].numpy()
prob_values = probs[0].numpy()

print("\n실제 정답:", true_name)
print("예측 결과:", pred_name)

print("\n[클래스별 점수(logit)]")
for name, value in zip(class_names, logit_values):
    print(f"{name:15s} : {value:.4f}")

print("\n[클래스별 확률(probability)]")
for name, value in zip(class_names, prob_values):
    print(f"{name:15s} : {value:.4f}")

# ==============================
# 시각화 1: 실제 웨이퍼 이미지
# ==============================
plt.figure(figsize=(4, 4))
plt.imshow(real_wafer, cmap="gray")
plt.title(f"True: {true_name}\nPred: {pred_name}")
plt.axis("off")
plt.show()

# ==============================
# 시각화 2: logit 점수 벡터
# ==============================
plt.figure(figsize=(10, 5))
plt.bar(range(len(class_names)), logit_values)
plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
plt.xlabel("Class Name")
plt.ylabel("Logit Score")
plt.title("Raw Output Vector (Logits)")
plt.grid(True, axis="y")
plt.tight_layout()
plt.show()

# ==============================
# 시각화 3: softmax 확률 벡터
# ==============================
plt.figure(figsize=(10, 5))
plt.bar(range(len(class_names)), prob_values)
plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
plt.xlabel("Class Name")
plt.ylabel("Probability")
plt.title("Softmax Probability Vector")
plt.ylim(0, 1)
plt.grid(True, axis="y")
plt.tight_layout()
plt.show()