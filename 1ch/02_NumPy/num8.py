import numpy as np

wafer = np.array([
    [0, 0, 1, 1, 0],
    [0, 2, 2, 1, 0],
    [1, 2, 2, 1, 1],
    [0, 1, 1, 0, 0],
    [0, 0, 1, 0, 0],
], dtype=np.float32)

min_v = wafer.min()
max_v = wafer.max()

scaled = (wafer - min_v) / (max_v - min_v + 1e-8)

print("min/max:", min_v, max_v)
print("scaled min/max:", scaled.min(), scaled.max())
print("scaled:\n", np.round(scaled, 2))
