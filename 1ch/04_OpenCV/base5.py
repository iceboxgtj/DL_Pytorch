import numpy as np
import cv2

img = np.zeros(
    (200, 200),
    dtype=np.uint8
)
img[30:70, 30:70] = 255 # [y범워 , x범위]

cv2.imshow("image", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
