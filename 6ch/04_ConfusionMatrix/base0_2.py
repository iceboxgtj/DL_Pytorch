import matplotlib.pyplot as plt
import numpy as np

# Confusion Matrix 예시 데이터
cm = np.array([[50, 3, 2],
              [4, 45, 1],
              [6, 2, 42]])

# 시각화
plt.figure(figsize=(8, 6))
plt.imshow(cm, cmap="Blues")
plt.colorbar()
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()
