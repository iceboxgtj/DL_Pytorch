from pathlib import Path
import pandas as pd
import numpy as np
import cv2

df = pd.read_pickle(Path(__file__).resolve().parents[1] / "data" / "LSWMD.pkl")
wafer = df["waferMap"].iloc[2].astype("uint8")

blurred = cv2.GaussianBlur(wafer, (3, 3), 0)
blurred_vis = (blurred * 127).astype(np.uint8)
blurred_big = cv2.resize(
    blurred_vis, None, fx=10, fy=10,
    interpolation=cv2.INTER_NEAREST
)

wafer_vis = (wafer * 127).astype(np.uint8)  # 0->0, 1->127, 2->254
wafer_big = cv2.resize(
    wafer_vis, None, fx=10, fy=10,
    interpolation=cv2.INTER_NEAREST
)

cv2.imshow("wafer", wafer_big)
cv2.imshow("blurred", blurred_big)
cv2.waitKey(0)
cv2.destroyAllWindows()
