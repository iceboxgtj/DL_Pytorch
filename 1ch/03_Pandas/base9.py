from pathlib import Path
import pandas as pd

df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")
print(df["waferMap"].iloc[0])
print(type(df["waferMap"].iloc[0]))
