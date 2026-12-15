import numpy as np

arr = np.array([[1, 5, 3],
                [8, 2, 6]])

print("전체 최댓값 위치:", np.argmax(arr))
print("행별 최댓값 위치:", np.argmax(arr, axis=1))
print("열별 최댓값 위치:", np.argmax(arr, axis=0))
