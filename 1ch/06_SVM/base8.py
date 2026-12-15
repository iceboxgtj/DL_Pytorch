from pathlib import Path
import pandas as pd
import numpy as np
import cv2

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier



df = pd.read_pickle(Path(__file__).resolve().parents[1] / "data" / "LSWMD.pkl")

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
    normalized = resized / 2.0
    flattened = normalized.flatten()

    X.append(flattened)
    y.append(df["label"].iloc[i])

X = np.array(X)
y = np.array(y).reshape(-1)

print("X 형태:", X.shape)
print("y 형태:", y.shape)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("학습 데이터:", X_train.shape, y_train.shape)
print("테스트 데이터:", X_test.shape, y_test.shape)


knn = KNeighborsClassifier(n_neighbors=5)
#svm = SVC(kernel="linear")
svm = SVC(kernel="rbf", C=1, gamma="scale")

knn.fit(X_train, y_train)
svm.fit(X_train, y_train)

pred_knn = knn.predict(X_test)
pred_svm = svm.predict(X_test)

print("KNN 정확도:", accuracy_score(y_test, pred_knn))
print("SVM 정확도:", accuracy_score(y_test, pred_svm))

cm_knn = confusion_matrix(y_test, pred_knn, labels=top_classes)
cm_svm = confusion_matrix(y_test, pred_svm, labels=top_classes)

print ("KNN Confusion Mat\n", cm_knn)
print ("SVM Confusion Mat\n", cm_svm)
