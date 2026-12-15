import numpy as np
import cv2

img = np.zeros((50, 50), dtype=np.uint8)
img[10:40, 10:40] = 200

cv2.imshow("test", img)
resized = cv2.resize(img,(200,200))
cv2.imshow("resized", resized)
cv2.waitKey(0)
cv2.destroyAllWindows()
