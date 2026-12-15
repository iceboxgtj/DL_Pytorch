from pathlib import Path
import pandas as pd
import cv2
import numpy as np

df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")
wafer = df["waferMap"].iloc[2].astype("uint8")

wafer_vis = (wafer * 127).astype("uint8")
colored = cv2.applyColorMap(wafer_vis, cv2.COLORMAP_JET)
colored_big = cv2.resize(
    colored, None, fx=10, fy=10,
    interpolation=cv2.INTER_NEAREST
)

cv2.imshow("colored", colored_big)
cv2.waitKey(0)
cv2.destroyAllWindows()
