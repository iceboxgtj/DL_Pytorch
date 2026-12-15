from pathlib import Path
import pandas as pd
import numpy as np

df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")


wafer = df["waferMap"].iloc[0]

print("=== 첫 샘플 픽셀 통계 ===")
print("shape:", wafer.shape)
print("min:", np.min(wafer))
print("max:", np.max(wafer))
print("mean:", float(np.mean(wafer)))

vals, counts = np.unique(wafer, return_counts=True)
print("\n=== 픽셀 값 분포 ===")
for v, c in zip(vals, counts):
    print(f"value {int(v)}: {int(c)}")
