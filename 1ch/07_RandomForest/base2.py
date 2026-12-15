from pathlib import Path
import numpy as np
import pandas as pd

def normalize_label(_v):
    while isinstance(_v, (list, tuple, np.ndarray)):
        if len(_v) == 0:
            return None
        _v = _v[0]
    if pd.isna(_v):
        return None
    return str(_v).strip() or None

df = pd.read_pickle(Path(__file__).resolve().parents[1] / "data" / "LSWMD.pkl")

df["label"] = df["failureType"].apply(normalize_label)

print(df["label"].head())
print(df["label"].value_counts().head(10))

df = df.dropna(subset=["label"])

top_classes = df["label"].value_counts().index[:2].tolist()
df = df[df["label"].isin(top_classes)]

print("classes:", top_classes)
print(df["label"].value_counts())
print("filtered:", len(df))
