from pathlib import Path
import pandas as pd
import cv2
import matplotlib.pyplot as plt

df = pd.read_pickle(Path(__file__).resolve().parents[1] / "data" / "LSWMD.pkl")

wafer = df["waferMap"].iloc[8].astype("uint8")

plt.hist(wafer.flatten(), bins=3) #bins = 3 3구간으로 나누어 막대그래프(히스토그램)
plt.title("Pixel Value Distribution")
plt.show()
