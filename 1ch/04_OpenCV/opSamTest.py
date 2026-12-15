from pathlib import Path
import pandas as pd
import cv2
import numpy as np

df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")

wafer = df["waferMap"].iloc[0].astype("uint8")

mask = np.where(wafer == 2, 255, 0).astype("uint8")

mask_big = cv2.resize(mask, None, fx=10, fy=10, interpolation=cv2.INTER_NEAREST) #fx 가로방향 10배 fy 세로방향 10배

cv2.imshow("defect_only", mask_big)
cv2.waitKey(0)
cv2.destroyAllWindows()
