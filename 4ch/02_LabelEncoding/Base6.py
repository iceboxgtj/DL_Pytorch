from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import pandas as pd
import numpy as np
import cv2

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

# 결측 제거
df = df.dropna(subset=["failureTypeName"]).reset_index(drop=True)

# 입력 데이터 준비
X = np.stack(df["waferMap_norm"].values)

# 문자열 라벨 준비
y = df["failureTypeName"].values

# 1. 먼저 train / test 분리
X_train, X_test, y_train_raw, y_test_raw = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 2. LabelEncoder는 train 라벨로만 학습
le = LabelEncoder()
le.fit(y_train_raw)

# 3. train / test 모두 같은 매핑으로 변환
y_train = le.transform(y_train_raw)
y_test = le.transform(y_test_raw) # 학습에 사용한 인코더로 변환 (미등록 클래스는 오류)

# 확인 출력
print("Train 입력 shape:", X_train.shape)
print("Test 입력 shape :", X_test.shape)

print("\nTrain 클래스 목록:")
print(le.classes_)

print("\nTrain 라벨 개수:", len(y_train))
print("Test 라벨 개수 :", len(y_test))

print("\n앞부분 train 문자열 라벨:")
print(y_train_raw[:10])

print("\n앞부분 train 숫자 라벨:")
print(y_train[:10])

print("\n앞부분 test 문자열 라벨:")
print(y_test_raw[:10])

print("\n앞부분 test 숫자 라벨:")
print(y_test[:10])
