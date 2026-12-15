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
from sklearn.model_selection import train_test_split
# 실무에서는 원본 분포의 테스트셋을 보존하고 학습셋만 균형 조정
train_df, test_df = train_test_split(df_binary, test_size=0.2, stratify=df_binary["failureTypeName"], random_state=42)
min_count = int(train_df["failureTypeName"].value_counts().min())
train_balanced = train_df.groupby("failureTypeName").sample(n=min_count, random_state=42)
assert set(train_balanced.index).isdisjoint(test_df.index)
print("Train before:\n", train_df["failureTypeName"].value_counts())
print("Train balanced:\n", train_balanced["failureTypeName"].value_counts())
print("Test original distribution:\n", test_df["failureTypeName"].value_counts())
