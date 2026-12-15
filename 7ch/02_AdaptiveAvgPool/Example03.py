from pathlib import Path
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))

inputs = [
    torch.randn(1, 32, 7, 7),
    torch.randn(1, 32, 9, 9),
    torch.randn(1, 32, 14, 14)
]

labels = ["7x7", "9x9", "14x14"]
feature_counts_before = []
feature_counts_after = []

for i, x in enumerate(inputs):
    pooled = adaptive_pool(x)

    print(f"입력 {labels[i]} shape:", x.shape)
    print(f"출력 {labels[i]} shape:", pooled.shape)
    print("-" * 40)

    feature_counts_before.append(x.numel())
    feature_counts_after.append(pooled.numel())


# ==============================
# 시각화
# ==============================

plt.figure(figsize=(8, 5))
x_axis = range(len(labels))

plt.bar(
    [i - 0.2 for i in x_axis],
    feature_counts_before,
    width=0.4,
    label="Before Pool"
)

plt.bar(
    [i + 0.2 for i in x_axis],
    feature_counts_after,
    width=0.4,
    label="After Pool"
)

plt.xticks(list(x_axis), labels)
plt.xlabel("Input Size")
plt.ylabel("Number of Values")
plt.title("Feature Count Before and After AdaptiveAvgPool2d")
plt.legend()
plt.grid(True, axis="y")
plt.show()