from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")

import numpy as np

# 중첩 배열을 문자열 라벨로 변환 (빈 배열은 미라벨)
def normalize_label(_x):
    while isinstance(_x, (list, tuple, np.ndarray)):
        if isinstance(_x, np.ndarray) and _x.ndim == 0:
            _x = _x.item()
            continue
        if len(_x) == 0:
            return None
        _x = _x[0]
    if pd.isna(_x):
        return None
    return str(_x).strip() or None

df["failureTypeName"] = df["failureType"].apply(normalize_label)


df["failureType_clean"] = df["failureTypeName"]
counts = df["failureType_clean"].value_counts()

plt.bar(counts.index.astype(str), counts.values)
plt.xticks(rotation=25)
plt.title("Failure Type Distribution")
plt.show()
