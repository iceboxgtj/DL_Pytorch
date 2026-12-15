import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC

# XOR 데이터
X = np.array([
    [0, 0],
    [1, 1],
    [0, 1],
    [1, 0]
])
y = np.array([0, 0, 1, 1])

# 모델
model_linear = SVC(kernel="linear",C = 1 )
model_rbf = SVC(kernel="rbf", C=1, gamma=1)

model_linear.fit(X, y)
model_rbf.fit(X, y)

# 격자 생성
xx, yy = np.meshgrid(
    np.linspace(-0.5, 1.5, 300),
    np.linspace(-0.5, 1.5, 300)
)
grid = np.c_[xx.ravel(), yy.ravel()]

# predict 기반 영역
Z_linear = model_linear.predict(grid).reshape(xx.shape)
Z_rbf = model_rbf.predict(grid).reshape(xx.shape)

# decision function 기반 경계선
Z_decision = model_linear.decision_function(grid)
Z_decision = Z_decision.reshape(xx.shape)

# ---- 3개 subplot ----
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

#  Linear SVM 영역
axes[0].contourf(xx, yy, Z_linear, alpha=0.3)
axes[0].scatter(X[:, 0], X[:, 1], c=y, s=100, edgecolors="k")
axes[0].set_title("Linear SVM (predict)")
axes[0].set_xlim(-0.5, 1.5)
axes[0].set_ylim(-0.5, 1.5)

#  RBF SVM 영역
axes[1].contourf(xx, yy, Z_rbf, alpha=0.3)
axes[1].scatter(X[:, 0], X[:, 1], c=y, s=100, edgecolors="k")
axes[1].set_title("RBF Kernel SVM")
axes[1].set_xlim(-0.5, 1.5)
axes[1].set_ylim(-0.5, 1.5)

#  Linear SVM 실제 결정 경계 (직선만)
axes[2].scatter(X[:, 0], X[:, 1], c=y, s=100, edgecolors="k")
axes[2].contour(xx, yy, Z_decision, levels=[0], colors="red")
axes[2].set_title("Linear SVM Decision Boundary")
axes[2].set_xlim(-0.5, 1.5)
axes[2].set_ylim(-0.5, 1.5)

plt.show()
