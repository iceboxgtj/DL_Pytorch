import numpy as np
from sklearn.neighbors import KNeighborsClassifier

# 임의 데이터 생성
X = np.array([
    [0, 0],
    [1, 1],
    [0, 1],
    [1, 0]
])

y = np.array([100, 200, 300, 400])

model = KNeighborsClassifier(n_neighbors=1)
model.fit(X, y)

print(model.predict([[0.9, 0.9]]))
