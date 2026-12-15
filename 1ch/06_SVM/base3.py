from pathlib import Path
import pandas as pd
import numpy as np
import cv2

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix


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
