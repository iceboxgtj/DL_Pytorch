import numpy as np
import cv2

img = np.random.randint(
    0, 256,
    (200, 200),
    dtype=np.uint8
)

_, binary = cv2.threshold(
    img,
    128,        # 이 값을 바꿔보세요!
    255,
    cv2.THRESH_BINARY
)

cv2.imshow("binary", binary)
cv2.waitKey(0)
cv2.destroyAllWindows()
