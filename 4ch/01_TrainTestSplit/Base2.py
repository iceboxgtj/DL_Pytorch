from pathlib import Path
from sklearn.model_selection import train_test_split


import numpy as np
import pandas as pd
import cv2

# 데이터 로드
df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")


def resize_wafer(image):
    return cv2.resize(image, (28, 28), interpolation=cv2.INTER_NEAREST)


def normalize_label(x):
    while isinstance(x, (list, tuple, np.ndarray)):
        if len(x) == 0:
            return None
        x = x[0]
    if pd.isna(x):
        return None
    return str(x).strip() or None


# 전체 데이터 적용
df = df[df["waferMap"].apply(lambda x: isinstance(x, np.ndarray) and x.ndim == 2 and x.size > 0)].copy()
df["waferMap_resized"] = df["waferMap"].apply(resize_wafer)

# 정규화 (0~2 → 0~1)
df["waferMap_norm"] = df["waferMap_resized"].apply(lambda x: x.astype(np.float32) / 2.0)

# 라벨 정규화
df["failureTypeName"] = df["failureType"].apply(normalize_label)

# 필요하면 결측 제거
df = df.dropna(subset=["failureTypeName"]).reset_index(drop=True)

# X: (N, 28, 28) 배열로 변환
X = np.stack(df["waferMap_norm"].values)

# y: 문자열 라벨
y = df["failureTypeName"].values

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
      
)
X_train_ori, X_test_ori, y_train_ori, y_test_ori = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y  
)


print(f"X_train shape: [{X_train.shape}] [{X_train_ori.shape}]")
print(f"X_test shape: [{X_test.shape}] [{X_test_ori.shape}]")
print(f"y_train shape: [{y_train.shape}] [{y_train_ori.shape}]")
print(f"y_test shape: [{y_test.shape}] [{y_test_ori.shape}]")

print("\ntrain label count:")
print(f"[{pd.Series(y_train).value_counts()}] \n[{pd.Series(y_train_ori).value_counts()}]")

print("\ntest label count:")
print(f"[{pd.Series(y_test).value_counts()}] \n[{pd.Series(y_test_ori).value_counts()}]")
