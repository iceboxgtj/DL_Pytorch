from pathlib import Path
import pandas as pd

# 모든 챕터가 공유하는 데이터 파일 (신뢰할 수 있는 PKL만 사용)
data_path = Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl"
df = pd.read_pickle(data_path)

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

selected = ["none", "Edge-Ring"]
df_binary = df[df["failureTypeName"].isin(selected)].copy()
counts = df_binary["failureTypeName"].value_counts().reindex(selected, fill_value=0)
if (counts == 0).any():
    raise SystemExit(f"선택한 클래스의 데이터가 부족합니다: {counts.to_dict()}")

min_count = int(counts.min())
df_balanced = df_binary.groupby("failureTypeName").sample(n=min_count, random_state=42).reset_index(drop=True)
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
counts.plot.bar(ax=axes[0], title="Before Balancing")
df_balanced["failureTypeName"].value_counts().reindex(selected).plot.bar(ax=axes[1], title="After Balancing")
plt.tight_layout()
plt.show()
