# 추가 실습: 기존 Dropout 벡터 그래프
from pathlib import Path
import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

torch.manual_seed(42)

x = torch.randn(1, 30)

dropout = nn.Dropout(0.5)
dropout.train()

before = x.clone()
after = dropout(x)

print("Dropout 적용 전:")
print(before)
print("Dropout 적용 후:")
print(after)

before_np = before.squeeze().numpy()
after_np = after.squeeze().numpy()

# ==============================
# 시각화
# ==============================

plt.figure(figsize=(10, 5))

plt.plot(before_np, marker="o", label="Before Dropout")
plt.plot(after_np, marker="s", label="After Dropout")
plt.title("Vector Before and After Dropout")
plt.xlabel("Index")
plt.ylabel("Value")
plt.legend()
plt.grid(True)
plt.show()
