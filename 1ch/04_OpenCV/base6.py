import numpy as np
import cv2

img = np.zeros(
    (26, 26),
    dtype=np.uint8
)

resized = cv2.resize(
    img,
    (28, 28)
)

print("before:", img.shape)
print("after:", resized.shape)
