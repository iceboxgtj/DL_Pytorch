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
print("전체 데이터 개수:", len(df))
print("실제 결측치:")
print(df.isnull().sum())
print("미라벨(빈 배열 포함):", df["failureTypeName"].isna().sum())
print("waferMap 내부 NaN 포함 샘플 수:", df["waferMap"].apply(lambda x: isinstance(x, np.ndarray) and np.isnan(x).any()).sum())
print("dropna 전:", len(df))
print("dropna 후:", len(df.dropna(subset=["waferMap", "failureTypeName"])))
