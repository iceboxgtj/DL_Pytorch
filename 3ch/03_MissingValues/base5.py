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
df_clean = df[df["failureTypeName"].notnull()]
print("정제 후:", len(df_clean))
print(f"보존율: {len(df_clean)/len(df)*100:.1f}%")
