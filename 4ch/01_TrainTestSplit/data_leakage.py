import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
X = np.arange(20, dtype=float).reshape(-1, 1)
train, test = train_test_split(X, test_size=0.2, random_state=42)
wrong = StandardScaler().fit(X)
right = StandardScaler().fit(train)
print("전체 평균:", wrong.mean_)
print("학습 평균:", right.mean_)
print("Test 변환:", right.transform(test))
