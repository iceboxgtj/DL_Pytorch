from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt


# ==============================
# 데이터 로드 및 전처리
# ==============================

df = pd.read_pickle("LSWMD.pkl")


def resize_wafer(image):
    return cv2.resize(
        image, (28, 28), interpolation=cv2.INTER_NEAREST
    )


def normalize_label(x):
    while isinstance(x, (list, tuple, np.ndarray)):
        if len(x) == 0:
            return None
        x = x[0]
    return str(x)


df["waferMap_resized"] = df["waferMap"].apply(resize_wafer)
df["waferMap_norm"] = df["waferMap_resized"].apply(
    lambda x: x / 2.0
)
df["failureTypeName"] = df["failureType"].apply(normalize_label)
df = df.dropna(subset=["failureTypeName"]).reset_index(drop=True)

X = np.stack(df["waferMap_norm"].values)
y = df["failureTypeName"].values

le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_train, X_test, y_train_raw, y_test_raw = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

y_train = le.transform(y_train_raw)

X_train_tensor = torch.tensor(
    X_train, dtype=torch.float32
).unsqueeze(1)

y_train_tensor = torch.tensor(
    y_train, dtype=torch.long
)


# ==============================
# Dataset / DataLoader
# ==============================

class WaferDataset(Dataset):
    def __init__(self, wafer_maps, labels):
        self.wafer_maps = wafer_maps
        self.labels = labels

    def __len__(self):
        return len(self.wafer_maps)

    def __getitem__(self, idx):
        return self.wafer_maps[idx], self.labels[idx]


train_loader = DataLoader(
    WaferDataset(X_train_tensor, y_train_tensor),
    batch_size=4,
    shuffle=True
)


# ==============================
# 공통 Feature Extractor
# ==============================

class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        print("입력:", x.shape)

        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        print("conv1 + pool 후:", x.shape)

        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)
        print("conv2 + pool 후:", x.shape)

        return x


# ==============================
# 1. AdaptiveAvgPool 없는 CNN
# ==============================

class FlattenCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = FeatureExtractor()
        self.fc = nn.Linear(32 * 7 * 7, num_classes)

    def forward(self, x):
        x = self.features(x)

        feature_map = x
        flat = x.view(x.size(0), -1)
        print("Flatten 후:", flat.shape)

        out = self.fc(flat)
        print("FC 후:", out.shape)

        return out, feature_map, flat


# ==============================
# 2. AdaptiveAvgPool 사용하는 CNN
# ==============================

class AdaptivePoolCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = FeatureExtractor()
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.features(x)

        feature_map = x
        pooled = self.global_pool(x)
        print("AdaptiveAvgPool2d 후:", pooled.shape)

        flat = pooled.view(pooled.size(0), -1)
        print("Flatten 후:", flat.shape)

        out = self.fc(flat)
        print("FC 후:", out.shape)

        return out, feature_map, pooled, flat


# ==============================
# 모델 실행
# ==============================

flatten_model = FlattenCNN(num_classes=len(le.classes_))
adaptive_model = AdaptivePoolCNN(num_classes=len(le.classes_))

images, labels = next(iter(train_loader))  # shuffle=True 이 옵션 때문에 랜덤하게 나온다
#특정 웨이퍼가 보고 싶다면
idx = 25

images = X_train_tensor[idx:idx+1]
labels = y_train_tensor[idx:idx+1]

print("=== FlattenCNN ===")
outputs_flatten, feature_map_flatten, flat_vector = flatten_model(images)
print("최종 출력 shape:", outputs_flatten.shape)

print("\n=== AdaptivePoolCNN ===")
outputs_adaptive, feature_map_adaptive, pooled_map, pooled_vector = adaptive_model(images)
print("최종 출력 shape:", outputs_adaptive.shape)


# ==============================
# 시각화
# ==============================

sample = images[0, 0].numpy()

# 첫 번째 채널만 시각화
before_map_flatten = feature_map_flatten[0, 0].detach().numpy()
before_map_adaptive = feature_map_adaptive[0, 0].detach().numpy()

after_value = pooled_map[0, 0, 0, 0].item()

flat_values = flat_vector[0].detach().numpy()[:50]
pooled_values = pooled_vector[0].detach().numpy()

plt.figure(figsize=(16, 8))

# 1. 입력 웨이퍼
plt.subplot(2, 3, 1)
plt.imshow(sample, cmap="gray")
plt.title("Input Wafer (28x28)")
plt.axis("off")

# 2. FlattenCNN의 마지막 feature map
plt.subplot(2, 3, 2)
plt.imshow(before_map_flatten, cmap="viridis")
plt.title(f"Before Flatten\nshape={before_map_flatten.shape}")
plt.axis("off")

# 3. AdaptivePoolCNN의 마지막 feature map
plt.subplot(2, 3, 3)
plt.imshow(before_map_adaptive, cmap="viridis")
plt.title(f"Before AdaptiveAvgPool\nshape={before_map_adaptive.shape}")
plt.axis("off")

# 4. Flatten 후 일부 값
plt.subplot(2, 3, 4)
plt.bar(np.arange(len(flat_values)), flat_values)
plt.title(f"Flatten Result (first 50)\nshape={flat_vector[0].shape}")
plt.xlabel("Index")
plt.ylabel("Value")

# 5. AdaptiveAvgPool 후 1x1
plt.subplot(2, 3, 5)
plt.imshow([[after_value]], cmap="viridis",
           vmin=before_map_adaptive.min(),
           vmax=before_map_adaptive.max())
plt.title(f"After AdaptiveAvgPool (1x1)\nvalue={after_value:.4f}")
plt.axis("off")

# 6. AdaptiveAvgPool 후 벡터 32개
plt.subplot(2, 3, 6)
plt.bar(np.arange(len(pooled_values)), pooled_values)
plt.title(f"After AdaptiveAvgPool + Flatten\nshape={pooled_vector[0].shape}")
plt.xlabel("Channel Index")
plt.ylabel("Value")

plt.tight_layout()
plt.show()


# ==============================
# 추가 출력
# ==============================

print("\n=== 비교 요약 ===")
print("FlattenCNN 마지막 feature map shape:", feature_map_flatten.shape)
print("FlattenCNN FC 입력 shape:", flat_vector.shape)

print("AdaptivePoolCNN 마지막 feature map shape:", feature_map_adaptive.shape)
print("AdaptivePoolCNN pooled shape:", pooled_map.shape)
print("AdaptivePoolCNN FC 입력 shape:", pooled_vector.shape)