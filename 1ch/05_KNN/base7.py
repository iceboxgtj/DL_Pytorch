from pathlib import Path
import pandas as pd
import numpy as np
import cv2
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 데이터 로딩
df = pd.read_pickle(Path(__file__).resolve().parents[1] / "data" / "LSWMD.pkl")

# 결측치 제거
df = df.dropna(subset=["failureType"])

# 예시로 2개 클래스만 사용

#classes = df["failureType"].value_counts().index[:2]
#df = df[df["failureType"].isin(classes)]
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


print(df)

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


print("입력 shape:", X.shape)
print("라벨 shape:", y.shape)


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2, #전체 샘플에서 20%는 테스트용으로 뺴라
    random_state=42, #랜덤 시드값
    stratify=y
)

print("train:", X_train.shape)
print("test:", X_test.shape)

model = KNeighborsClassifier(n_neighbors=3)

model.fit(X_train, y_train) # X_train 이 입력값 y_train이 정답

pred = model.predict(X_test) #X_test는 테스트용 입력값 pred는 예측값

acc = accuracy_score(y_test, pred) #y_test는 테스트용 정답 pred는 예측값

print("Accuracy:", acc) #정답률
