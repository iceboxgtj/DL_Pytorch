from pathlib import Path
import pandas as pd
import numpy as np
import cv2

df = pd.read_pickle(Path(__file__).resolve().parents[1] / "data" / "LSWMD.pkl")

wafer = df["waferMap"].iloc[0]
wafer = wafer.astype("uint8")

print(wafer)

cv2.imshow("wafer", wafer)


wafer_vis = (wafer * 127).astype(np.uint8)  # 0->0, 1->127, 2->254
wafer_big = cv2.resize(wafer_vis, None, fx=10, fy=10, interpolation=cv2.INTER_NEAREST) #fx 가로방향 10배 fy 세로방향 10배
print(f"wafer_big\n{wafer_big}")
cv2.imshow("wafer_big", wafer_big)

cv2.waitKey(0)
cv2.destroyAllWindows()
