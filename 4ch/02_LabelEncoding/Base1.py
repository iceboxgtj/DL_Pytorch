from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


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
    stratify=y
)
# 인코더 생성
le = LabelEncoder()

# 클래스 학습
le.fit(y)

# 숫자로 변환
encoded_y = le.transform(y)

# 클래스 목록 확인
print(le.classes_)
# 출력: ['Center' 'Donut' 'Edge-Loc' 
#       'Random' 'none']

# 변환 결과 확인
print("\n\n********* 문자로 출력 *****************")
print(y[20:40])
print("\n\n###########숫자로 변환된거 출력############")
print(encoded_y[20:40])
#Center    -> 0
#Donut     -> 1
#Edge-Loc  -> 2
#Edge-Ring -> 3
#Loc       -> 4
#Random    -> 5
#Scratch   -> 6
#none      -> 7
