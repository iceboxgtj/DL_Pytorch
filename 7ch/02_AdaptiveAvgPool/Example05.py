from pathlib import Path
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt

# 데이터 로드
df = pd.read_pickle(str(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl"))

def resize_wafer(image):
    return cv2.resize(
        image, (28, 28), interpolation=cv2.INTER_NEAREST
    )

# Base1Ex3.py 흐름 재사용
sample = resize_wafer(df["waferMap"].iloc[19]) / 2.0
sample_tensor = torch.tensor(
    sample, dtype=torch.float32
).unsqueeze(0).unsqueeze(0)

print("원본 웨이퍼 shape:", sample.shape)
print("모델 입력 shape:", sample_tensor.shape)

# Conv + Pool + AdaptiveAvgPool2d
conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
relu = nn.ReLU()
pool = nn.MaxPool2d(2)
global_pool = nn.AdaptiveAvgPool2d((1, 1))

x = conv1(sample_tensor)
x = relu(x)
x = pool(x)

x = conv2(x)
x = relu(x)
x = pool(x)

print("두 번의 Conv+Pool 후 shape:", x.shape)

pooled = global_pool(x)
print("AdaptiveAvgPool2d 후 shape:", pooled.shape)

flatten = pooled.view(pooled.size(0), -1)
print("Flatten 후 shape:", flatten.shape)


# ==============================
# 시각화
# ==============================

# 첫 번째 채널만 확인
before_map = x[0, 0].detach().numpy()
after_value = pooled[0, 0, 0, 0].item()

plt.figure(figsize=(14, 4))

# 1. 원본 웨이퍼
plt.subplot(1, 3, 1)
plt.imshow(sample, cmap="gray")
plt.title("Original Wafer (28x28)")
plt.axis("off")

# 2. AdaptiveAvgPool2d 적용 전 feature map
plt.subplot(1, 3, 2)
plt.imshow(before_map, cmap="viridis")
plt.title(f"Feature Map Before AdaptiveAvgPool\nshape={before_map.shape}")
plt.axis("off")

# 3. AdaptiveAvgPool2d 적용 후 1x1
plt.subplot(1, 3, 3)
plt.imshow([[after_value]], cmap="viridis", vmin=before_map.min(), vmax=before_map.max())
plt.title(f"After AdaptiveAvgPool (1x1)\nvalue={after_value:.4f}")
plt.axis("off")

plt.tight_layout()
plt.show()



manual_mean = before_map.mean()
print(f"직접 평균: {manual_mean:.6f}")
print(f"AdaptiveAvgPool 결과: {after_value:.6f}")