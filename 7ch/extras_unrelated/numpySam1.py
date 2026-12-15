import numpy as np

features = np.array([
 [12, 20, 3, 5],
 [ 8, 10, 2, 2],
 [21, 29, 5, 6]
])

# 1. 첫 번째 행
print(features[0]) # [12, 20, 3, 5]

# 2. 마지막 행
print(features[-1]) # [21, 29, 5, 6]

# 3. Source 길이 열
print(features[:, 0]) # [12, 8, 21]

# 4. 단어 수 두 열
print(features[:, 2:4]) # [[3,5],[2,2],[5,6]]

# 5. 첫 두 데이터 전체
print(features[0:2, :]) # [[12,20,3,5],[8,10,2,2]]
