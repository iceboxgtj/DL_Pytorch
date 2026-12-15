import numpy as np

arr = np.array([1, 2, 3, 4, 5, 6])

reshaped = arr.reshape((2, 3))

print("원본 shape:", arr.shape)
print("변경 후 shape:", reshaped.shape)
print("\n변경된 배열:")
print(reshaped)
