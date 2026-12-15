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
import cv2
import torch
from sklearn.model_selection import train_test_split
selected = ["none", "Edge-Ring"]
df_binary = df_clean[df_clean["failureTypeName"].isin(selected)]
train_df, test_df = train_test_split(df_binary, test_size=0.2, stratify=df_binary["failureTypeName"], random_state=42)
min_count = int(train_df["failureTypeName"].value_counts().min())
train_df = train_df.groupby("failureTypeName").sample(n=min_count, random_state=42)

def to_tensors(_df):
    images = np.stack([cv2.resize(x, (28, 28), interpolation=cv2.INTER_NEAREST) for x in _df["waferMap"]])
    X = torch.tensor(images[:, None], dtype=torch.float32) / 2.0
    y = torch.tensor(_df["failureTypeName"].map({"none": 0, "Edge-Ring": 1}).to_numpy(), dtype=torch.long)
    return X, y

X_train, y_train = to_tensors(train_df)
X_test, y_test = to_tensors(test_df)
assert set(train_df.index).isdisjoint(test_df.index)
print("Train:", X_train.shape, y_train.shape, torch.bincount(y_train))
print("Test:", X_test.shape, y_test.shape, torch.bincount(y_test))
print("dtype:", X_train.dtype, y_train.dtype)
print("unique:", torch.unique(X_train))
