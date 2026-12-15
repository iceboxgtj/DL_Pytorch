import numpy as np
import cv2

img = np.random.randint(
    0, 256,
    (5, 5),
    dtype=np.uint8
)

normalized = cv2.normalize(
    img,
    None,
    0, 1,           # 새 범위
    cv2.NORM_MINMAX,
    dtype=cv2.CV_32F
)

print(normalized)
