import numpy as np

arr = np.array([1, 2, 3, 4, 5, 6])
# [1, 2, 3, 4, 5, 6] 여기에 7을 추가로 넣고 해보고
# [1, 2, 3, 4, 5, 6] 여기에 6을 빼고 해보세요

reshaped = arr.reshape((2, 3))
#reshaped = arr.reshape((-1, 3)) #자동 크기 조절 '-1'인 부분이 자동 뒤에 3을 고정

print("원본 shape:", arr.shape)
print("변경 후 shape:", reshaped.shape)
print("\n변경된 배열:")
print(reshaped)
