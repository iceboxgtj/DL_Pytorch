import numpy as np

wafer = np.array([[0, 1, 0],
                  [1, 1, 0],
                  [0, 0, 1]])

print("웨이퍼 맵 shape:", wafer.shape)
print("총 결함 수:", np.sum(wafer))
print("결함 비율:", np.mean(wafer))
