from pathlib import Path
import pandas as pd
import cv2

df = pd.read_pickle(Path(__file__).resolve().parents[1] / "data" / "LSWMD.pkl")

wafer = df["waferMap"].iloc[0].astype("uint8")

resized = cv2.resize(wafer, (28, 28), interpolation=cv2.INTER_NEAREST)

print(resized.shape)
