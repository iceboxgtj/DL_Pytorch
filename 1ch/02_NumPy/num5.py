import numpy as np

wafer = np.array([
    [0, 0, 1, 1, 0],
    [0, 2, 2, 1, 0],
    [1, 2, 2, 1, 1],
    [0, 1, 1, 0, 0],
    [0, 0, 1, 0, 0],
])

mask = wafer > 1
ys, xs = np.where(mask)

print("결함 좌표 개수:", len(xs))

if len(xs) == 0:
    print("결함 없음")
else:
    cy = ys.mean()
    cx = xs.mean()
    print("centroid (y, x):", (cy, cx))

    dist = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2)
    print("centroid로부터 거리:", dist)
    print("centroid로부터 평균 거리:", dist.mean())
    print("centroid로부터 최대 거리:", dist.max())
