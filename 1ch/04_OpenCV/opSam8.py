from pathlib import Path
import pandas as pd
import numpy as np
import cv2

df = pd.read_pickle(Path(__file__).resolve().parents[1] / "data" / "LSWMD.pkl")
wafer = df["waferMap"].iloc[2].astype("uint8")
wafer_vis = (wafer * 127).astype(np.uint8)  # 0->0, 1->127, 2->254

edges = cv2.Canny(wafer_vis, 50, 150)
edges_big = cv2.resize(
    edges, None, fx=10, fy=10,
    interpolation=cv2.INTER_NEAREST
)

cv2.imshow("edges", edges_big)
cv2.waitKey(0)
cv2.destroyAllWindows()
