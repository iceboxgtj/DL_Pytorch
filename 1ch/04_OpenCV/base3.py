import numpy as np
import cv2

img = np.array([
    [10, 200],
    [150, 30]
], dtype=np.uint8)

_, binary = cv2.threshold(
    img, 100, 255,
    cv2.THRESH_BINARY
)

print(binary)
