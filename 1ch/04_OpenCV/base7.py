import numpy as np
import cv2

img = np.random.randint(
    0, 256,
    (5, 5),
    dtype=np.uint8
)

_, binary = cv2.threshold(
    img,
    128,        # 임계값
    255,        # 최대값
    cv2.THRESH_BINARY
)
print(f"img\n{img}")
print(f"binary\n{binary}")
