import numpy as np

arr = np.array([[1, 2, 3],
                [4, 5, 6]])

print("shape:", arr.shape)
print("dtype:", arr.dtype)


print("원본:", arr.dtype)

arr = arr.astype(np.float32)
print("변환 후:", arr.dtype)
