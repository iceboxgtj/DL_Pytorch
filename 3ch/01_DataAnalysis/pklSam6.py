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
labels = df["failureTypeName"]
empty_df = df[labels.isna()]
normal_df = df[labels.eq("none")]
defect_df = df[labels.notna() & labels.ne("none")]
print("전체 샘플:", len(df))
print("미라벨 샘플:", len(empty_df))
print("정상 샘플:", len(normal_df))
print("결함 샘플:", len(defect_df))
labeled_count = len(normal_df) + len(defect_df)
if labeled_count:
    print("라벨 있는 데이터 중 결함 비율(%):", round(len(defect_df) / labeled_count * 100, 2))
print(defect_df["failureTypeName"].value_counts())
