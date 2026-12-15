import numpy as np

wafer = np.array([[1, 2],
                  [3, 4]])

# 2D를 1D로 flatten
flattened = wafer.reshape(-1)
print("Flatten:", flattened)
print("shape:", flattened.shape)

# 배치 차원 추가
tensor = wafer.reshape((1, 4))
print("\n텐서:", tensor)
print("shape:", tensor.shape)
