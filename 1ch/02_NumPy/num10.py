import numpy as np

wafer = np.array([
    [0, 0, 1, 0],
    [0, 2, 2, 1],
    [1, 2, 2, 1],
    [0, 1, 0, 0],
])

rot90 = np.rot90(wafer, k=1)
rot180 = np.rot90(wafer, k=2)
flip_lr = np.flip(wafer, axis=1) # 좌우 반전
flip_ud = np.flip(wafer, axis=0) # 상하 반전

print("원본:\n", wafer)
print("\nrot90:\n", rot90)
print("\nrot180:\n", rot180)
print("\nflip_lr:\n", flip_lr)
print("\nflip_ud:\n", flip_ud)
