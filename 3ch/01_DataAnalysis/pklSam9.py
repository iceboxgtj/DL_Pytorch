from pathlib import Path
import pandas as pd

df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")


shapes = df["waferMap"].apply(lambda x: x.shape)

print("=== waferMap shape 분포 ===")
print(shapes.value_counts())

print("\n가장 흔한 shape:", shapes.value_counts().index[0])
