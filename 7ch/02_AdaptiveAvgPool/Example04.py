from pathlib import Path
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

feature_map = torch.tensor([
    [
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
        [6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        [7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0]
    ]
], dtype=torch.float32).unsqueeze(0)

print("입력 shape:", feature_map.shape)

adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
pooled = adaptive_pool(feature_map)

print("출력 shape:", pooled.shape)
print("1x1 값:", pooled[0, 0, 0, 0].item())

manual_mean = feature_map.mean().item()
print("직접 계산한 평균:", manual_mean)


# ==============================
# 시각화
# ==============================

original = feature_map[0, 0].numpy()
pooled_value = pooled[0, 0, 0, 0].item()

plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
plt.imshow(original, cmap="viridis")
plt.title("Original 7x7 Map")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow([[pooled_value]], cmap="viridis", vmin=feature_map.min(), vmax=feature_map.max())
plt.title("Average Value (1x1)")
plt.axis("off")

plt.tight_layout()
plt.show()