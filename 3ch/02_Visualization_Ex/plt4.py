# 기존 2CH_Ex 추가 실습 (공통 데이터 경로 적용)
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

classes = df["failureType_clean"].dropna().unique()[:5]

plt.figure(figsize=(10,3))
for i, cls in enumerate(classes):
    sample = df[df["failureType_clean"] == cls].iloc[0]
    plt.subplot(1,5,i+1)
    plt.imshow(sample['waferMap'], cmap='gray', vmin=0, vmax=2, interpolation="nearest")
    plt.title(cls)
    plt.axis('off')

plt.tight_layout()
plt.show()
