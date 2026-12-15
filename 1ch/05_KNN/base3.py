from sklearn.neighbors import KNeighborsClassifier

model = KNeighborsClassifier(n_neighbors=3)
print(model)

X = [[0], [1], [2], [3]]
y = [0, 0, 1, 1]

model.fit(X, y)

pred = model.predict([[1.5]]) # 1.6도 입력해보자
print("예측:", pred)
