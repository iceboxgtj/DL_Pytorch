from pathlib import Path
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

x = torch.randn(1, 32, 7, 7)
print("입력 shape:", x.shape)

adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
pooled = adaptive_pool(x)
print("AdaptiveAvgPool2d 후 shape:", pooled.shape)

flatten = nn.Flatten()
x_flat = flatten(pooled)
print("Flatten 후 shape:", x_flat.shape)

fc = nn.Linear(32, 10)
out = fc(x_flat)
print("FC 후 shape:", out.shape)


# ==============================
# 시각화
# ==============================

original_map = x[0, 0].detach().numpy()
pooled_value = pooled[0, 0].item()

plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
plt.imshow(original_map, cmap="viridis")
plt.title("Original Feature Map (7x7)")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow([[pooled_value]], cmap="viridis")
plt.title("After AdaptiveAvgPool (1x1)")
plt.axis("off")

plt.tight_layout()
plt.show()