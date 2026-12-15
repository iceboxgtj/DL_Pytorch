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

# 학습용 유효 이미지와 라벨만 선택
valid = df["waferMap"].apply(lambda x: isinstance(x, np.ndarray) and x.ndim == 2 and x.size > 0 and np.isin(x, [0, 1, 2]).all())
df_clean = df[valid & df["failureTypeName"].notna()].reset_index(drop=True)
before = df["failureTypeName"].value_counts()
after = df_clean["failureTypeName"].value_counts().reindex(before.index, fill_value=0)
print(pd.DataFrame({"before": before, "after": after, "change_pct": (after-before)/before*100}))
print("미라벨 제거:", df["failureTypeName"].isna().sum())
