from pathlib import Path
import pandas as pd

df = pd.read_pickle(Path(__file__).resolve().parents[1] / "data" / "LSWMD.pkl")
df["failureTypeCount"] = df["failureType"].apply(str)
print(df["failureTypeCount"].value_counts())
