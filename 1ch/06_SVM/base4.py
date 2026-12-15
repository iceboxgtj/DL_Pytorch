from pathlib import Path
import pandas as pd
import numpy as np
import cv2
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")

# 결함 유형이 없는 데이터 제거
df = df.dropna(subset=["failureType"])

# 가장 많은 2개 클래스 선택
def normalize_label(_v):
    while isinstance(_v, (list, tuple, np.ndarray)):
        if len(_v) == 0:
            return None
        _v = _v[0]
    if pd.isna(_v):
        return None
    return str(_v).strip() or None

df["label"] = df["failureType"].apply(normalize_label)
df = df.dropna(subset=["label"])

top_classes = df["label"].value_counts().index[:2].tolist()
df = df[df["label"].isin(top_classes)]



print("선택된 클래스:", top_classes)
print("전체 샘플 수:", len(df))

X = []
y = []

for i in range(len(df)):
    wafer = df["waferMap"].iloc[i].astype("uint8")
    resized = cv2.resize(wafer, (28, 28), interpolation=cv2.INTER_NEAREST)
    normalized = resized.astype(np.float32) / 2.0
    flattened = normalized.flatten()

    X.append(flattened)
    y.append(df["label"].iloc[i])

X = np.array(X)
y = np.array(y)

print("X 형태:", X.shape)
print("y 형태:", y.shape)
