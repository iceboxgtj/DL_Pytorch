from pathlib import Path
import pandas as pd
import cv2

df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")

wafer = df["waferMap"].iloc[0]
wafer = wafer.astype("uint8")

_, binary = cv2.threshold(
    wafer,
    1,              # 임계값
    255,
    cv2.THRESH_BINARY
)

binary_big = cv2.resize(binary, None, fx=10, fy=10, interpolation=cv2.INTER_NEAREST) #fx 가로방향 10배 fy 세로방향 10배

cv2.imshow("binary_big", binary_big)
cv2.waitKey(0)
cv2.destroyAllWindows()
