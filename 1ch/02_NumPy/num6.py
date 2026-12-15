import numpy as np

wafer = np.array([
    [0, 0, 1, 1, 0, 0],
    [0, 2, 2, 1, 0, 0],
    [1, 2, 2, 1, 1, 0],
    [0, 1, 1, 0, 0, 0],
    [0, 0, 1, 0, 2, 2],
    [0, 0, 1, 0, 2, 2],
])

mask = wafer > 1
ys, xs = np.where(mask)

if len(xs) == 0:
    print("결함 없음")
else:
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()

    roi = wafer[y0:y1+1, x0:x1+1]
    print("bbox y:", (y0, y1), "x:", (x0, x1))
    print("roi shape:", roi.shape)
    print("roi:\n", roi)
