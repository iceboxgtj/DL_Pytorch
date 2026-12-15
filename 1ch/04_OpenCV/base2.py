import numpy as np
import cv2

img = np.zeros((5, 5), dtype=np.uint8)
img[2, 2] = 255

print(img)
