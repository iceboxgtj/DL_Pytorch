# PDF 35 | Feature map 시각화 (미학습 필터)
import torch
import torch.nn as nn

torch.manual_seed(42)
import matplotlib.pyplot as plt
x = torch.zeros(1, 1, 28, 28)
x[:, :, 8:20, 10:18] = 1
conv = nn.Conv2d(1, 4, 3, padding=1)
with torch.no_grad():
    y = conv(x)
fig, axes = plt.subplots(1, 5)
axes[0].imshow(x[0, 0], cmap="gray")
axes[0].set_title("Input")
for i in range(4):
    axes[i + 1].imshow(y[0, i], cmap="gray")
    axes[i + 1].set_title(f"Map {i}")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()
