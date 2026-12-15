from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def normalize_label(_v):
    while isinstance(_v, (list, tuple, np.ndarray)):
        if len(_v) == 0:
            return None
        _v = _v[0]
    if pd.isna(_v):
        return None
    return str(_v).strip() or None

df = pd.read_pickle(Path(__file__).resolve().parents[1] / "data" / "LSWMD.pkl")

df["label"] = df["failureType"].apply(normalize_label)

print(df["label"].head())
print(df["label"].value_counts().head(10))

df = df.dropna(subset=["label"])

top_classes = df["label"].value_counts().index[:2].tolist()
df = df[df["label"].isin(top_classes)]

print("classes:", top_classes)
print(df["label"].value_counts())
print("filtered:", len(df))

IMAGE_SIZE = 28
wafer = np.array(df["waferMap"].iloc[0]).astype(np.float32)
resized = cv2.resize(
    wafer,
    (IMAGE_SIZE, IMAGE_SIZE),
    interpolation=cv2.INTER_NEAREST
)

print("원본 shape:", wafer.shape)
print("변경 shape:", resized.shape)
print("원본 값:", np.unique(wafer))
print("변경 값:", np.unique(resized))
