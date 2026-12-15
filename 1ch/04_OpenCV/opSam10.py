from pathlib import Path
import pandas as pd
import numpy as np
import cv2

df = pd.read_pickle(Path(__file__).resolve().parents[1] / "data" / "LSWMD.pkl")
wafer = df["waferMap"].iloc[2].astype("uint8")

mask = wafer == 2
ys, xs = np.where(mask)

wafer_vis = (wafer * 127).astype("uint8")

if len(xs) > 0:
    cy = ys.mean()
    cx = xs.mean()
    wafer_big = cv2.resize(
        wafer_vis, None, fx=10, fy=10,
        interpolation=cv2.INTER_NEAREST
    )
    cv2.circle(
        wafer_big,
        (int(cx * 10), int(cy * 10)),
        20, 255, -1
    )
    cv2.imshow("center", wafer_big)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
