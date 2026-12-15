from pathlib import Path
import pandas as pd
import numpy as np
import cv2
from sklearn.preprocessing import LabelEncoder

# 데이터 로드
df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")

# 웨이퍼 맵 크기 통일
def resize_wafer(image):
    return cv2.resize(image, (28, 28), interpolation=cv2.INTER_NEAREST)

# 라벨 정리
def normalize_label(x):
    while isinstance(x, (list, tuple, np.ndarray)):
        if len(x) == 0:
            return None
        x = x[0]
    if pd.isna(x):
        return None
    return str(x).strip() or None

# 전처리 적용
df = df[df["waferMap"].apply(lambda x: isinstance(x, np.ndarray) and x.ndim == 2 and x.size > 0)].copy()
df["waferMap_resized"] = df["waferMap"].apply(resize_wafer)
df["waferMap_norm"] = df["waferMap_resized"].apply(lambda x: x.astype(np.float32) / 2.0)
df["failureTypeName"] = df["failureType"].apply(normalize_label)
df = df.dropna(subset=["failureTypeName"]).reset_index(drop=True)



# 입력 데이터 준비
X = np.stack(df["waferMap_norm"].values)

# 라벨 데이터 준비
y = df["failureTypeName"].values

# 라벨 인코딩
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# 확인
print("입력 데이터 shape:", X.shape)
print("라벨 데이터 shape:", y.shape)

print("\n고유한 클래스:")
print(le.classes_)

print("\n클래스별 개수:")
print(pd.Series(y).value_counts())

print("\n앞부분 문자열 라벨:")
print(y[:10])

print("\n앞부분 숫자 라벨:")
print(y_encoded[:10])
