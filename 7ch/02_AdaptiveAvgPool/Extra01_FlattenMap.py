# 추가 실습: Flatten 7x7 → 1x49
from pathlib import Path
import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

# 더미 feature map 생성
x = torch.randn(1, 32, 7, 7)
print("입력 shape:", x.shape)

# Flatten
flatten = nn.Flatten()
x_flat = flatten(x)
print("Flatten 후 shape:", x_flat.shape)

# FC layer
fc = nn.Linear(32 * 7 * 7, 10)
out = fc(x_flat)
print("FC 후 shape:", out.shape)


# ==============================
# 시각화
# ==============================

# 첫 번째 채널만 선택
before = x[0, 0].detach().numpy()          # (7, 7)
after = before.reshape(1, 49)              # (1, 49)

plt.figure(figsize=(12, 4))

# 원래 2차원 feature map
plt.subplot(1, 2, 1)
plt.imshow(before, cmap="viridis")
plt.title("Before Flatten (7x7)")
plt.axis("off")

# Flatten 후 1차원으로 펴진 모습
plt.subplot(1, 2, 2)
plt.imshow(after, cmap="viridis", aspect="auto")
plt.title("After Flatten (1x49)")
plt.yticks([])
plt.xlabel("Flattened Index")

plt.tight_layout()
plt.show()