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

df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")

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

X = []
y = []

for i in range(len(df)):
    wafer = np.array(df["waferMap"].iloc[i]).astype(np.float32)

    resized = cv2.resize(
        wafer,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_NEAREST
    )
    v_min = float(resized.min())
    v_max = float(resized.max())
    if v_max - v_min < 1e-9:
        normalized = np.zeros_like(resized, dtype=np.float32)
    else:
        normalized = (resized - v_min) / (v_max - v_min)

    flattened = normalized.flatten()
    X.append(flattened)
    y.append(df["label"].iloc[i])

X = np.array(X, dtype=np.float32)
y = np.array(y)

print("X shape:", X.shape)
print("y shape:", y.shape)


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y #y를 기준으로 비율에 맞게 뽑아라
)

print("train:", X_train.shape, y_train.shape)
print("test :", X_test.shape, y_test.shape)

tree_counts = [3, 5, 10, 20, 50, 100, 200, 500]
for count in tree_counts:

    rf = RandomForestClassifier(
        n_estimators=count,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    rf.fit(X_train, y_train)

    print("fit done")

    pred = rf.predict(X_test)

    acc = accuracy_score(y_test, pred)
    cm = confusion_matrix(y_test, pred, labels=top_classes)

    print(f"[{count}]RF Accuracy:", acc)
    print(f"[{count}]Confusion Matrix:")
    print(f"{cm}")
