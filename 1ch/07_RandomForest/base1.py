from pathlib import Path
import pandas as pd

df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")

print(df.shape)
print(df.columns)
print(df.head())
