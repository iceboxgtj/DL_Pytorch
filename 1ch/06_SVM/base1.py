import numpy as np
from sklearn.svm import SVC

X = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])
y = np.array([0, 0, 1, 1])

#model = SVC(kernel="linear") #rbf
model = SVC(kernel="rbf") #rbf
model.fit(X, y)

print(model.predict([[0.9, 0.9]]))
