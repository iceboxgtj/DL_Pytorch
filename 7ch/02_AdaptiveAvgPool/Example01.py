from pathlib import Path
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

# feature map 하나 선택
before = x[0, 0].detach().numpy()

# flatten 데이터 일부
flat_values = x_flat[0].detach().numpy()

plt.figure(figsize=(8, 4))

# 원래 feature map
plt.subplot(1, 2, 1)
plt.imshow(before, cmap="viridis")
plt.title("One Feature Map (7x7)")
plt.axis("off")

# flatten 결과 일부 시각화
plt.subplot(1, 2, 2)
plt.bar(
    np.arange(50),
    flat_values[:50]
)

plt.title("Flatten Result (first 50 values)")
plt.xlabel("Index")
plt.ylabel("Value")

plt.tight_layout()
plt.show()