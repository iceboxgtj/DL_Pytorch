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

# 라벨 인코더 준비
le = LabelEncoder()
le.fit(y)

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
# 1. 저장된 모델 파일 읽기
# ==============================
model_path = "wafer_cnn.pth"
loaded_state = torch.load(model_path, map_location="cpu")
print(f"모델 파일 읽기 완료: {model_path}")

# ==============================
# 2. state_dict에서 클래스 수 확인
# ==============================
num_classes = loaded_state["fc.bias"].shape[0]
print("저장된 클래스 수:", num_classes)

# ==============================
# 3. 새 모델 구조 생성
# ==============================
loaded_model = GoodCNN(num_classes)
print("새 모델 구조 생성 완료")

# ==============================
# 4. 저장된 파라미터 적용
# ==============================
loaded_model.load_state_dict(loaded_state)
print("load_state_dict() 적용 완료")

# ==============================
# 5. 추론 모드 전환
# ==============================
loaded_model.eval()
print("eval() 적용 완료")

# ==============================
# 6. 실제 웨이퍼 샘플 1개 선택
# ==============================
sample_index = 0
real_wafer = X[sample_index]
true_name = y[sample_index]

real_tensor = torch.tensor(real_wafer, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

print("입력 텐서 shape:", real_tensor.shape)
print("실제 정답 라벨:", true_name)

# ==============================
# 7. 예측 수행
# ==============================
with torch.no_grad():
    output = loaded_model(real_tensor)
    probs = torch.softmax(output, dim=1)
    pred_index = torch.argmax(probs, dim=1).item()

pred_name = le.inverse_transform([pred_index])[0]

print("예측 클래스 번호:", pred_index)
print("예측 클래스 이름:", pred_name)
print("클래스별 확률:")
print(probs.numpy())

# ==============================
# 시각화 1: 실제 웨이퍼 + 예측 결과
# ==============================
plt.figure(figsize=(4, 4))
plt.imshow(real_wafer, cmap="gray")
plt.title(f"True: {true_name}\nPred: {pred_name}")
plt.axis("off")
plt.show()

# ==============================
# 시각화 2: 클래스별 확률
# ==============================
class_names = le.classes_
prob_values = probs[0].numpy()

plt.figure(figsize=(10, 5))
plt.bar(range(len(class_names)), prob_values)
plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
plt.xlabel("Class Name")
plt.ylabel("Probability")
plt.title("Prediction Probability for One Real Wafer Sample")
plt.ylim(0, 1)
plt.grid(True, axis="y")
plt.tight_layout()
plt.show()

# ==============================
# 시각화 3: 전체 파이프라인 흐름도
# ==============================
steps = [
    "1. wafer_cnn.pth Load",
    "2. torch.load() state_dict Read",
    "3. GoodCNN ",
    "4. load_state_dict() Apply",
    "5. eval() Mode Change",
    "6. Wafer Sample",
    "7. Model Validation"
]

y_pos = list(range(len(steps), 0, -1))

plt.figure(figsize=(9, 5))
plt.plot([1] * len(steps), y_pos, marker="o")

for i, step in enumerate(steps):
    plt.text(1.03, y_pos[i], step, va="center")

plt.xlim(0.9, 1.8)
plt.ylim(0.5, len(steps) + 0.5)
plt.xticks([])
plt.yticks([])
plt.title("Model Save / Load Inference Pipeline")
plt.grid(True, axis="y")
plt.tight_layout()
plt.show()