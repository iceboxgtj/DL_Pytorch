from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")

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

print("classes:", top_classes)
print(df["label"].value_counts())
print("filtered:", len(df))

IMAGE_SIZE = 28

X = []
y = []

for i in range(len(df)):
    wafer = np.array(df["waferMap"].iloc[i]).astype(np.float32)

    resized = cv2.resize(
        wafer, (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    v_min = float(resized.min())
    v_max = float(resized.max())
    if v_max - v_min < 1e-9:
        normalized = np.zeros_like(resized, dtype=np.float32)
    else:
        normalized = (resized - v_min) / (v_max - v_min)

    X.append(normalized.flatten())
    y.append(df["label"].iloc[i])

X = np.array(X, dtype=np.float32)
y = np.array(y)

print("X shape:", X.shape)
print("y shape:", y.shape)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

print("train:", X_train.shape, y_train.shape)
print("test :", X_test.shape, y_test.shape)



knn = KNeighborsClassifier(n_neighbors=3)

svm = SVC(kernel="linear", class_weight="balanced")

rf = RandomForestClassifier(
    n_estimators=10,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

print("models ready")

knn.fit(X_train, y_train)
svm.fit(X_train, y_train)
rf.fit(X_train, y_train)

print("fit done")



pred_knn = knn.predict(X_test)
pred_svm = svm.predict(X_test)
pred_rf = rf.predict(X_test)

print("KNN Accuracy:",
    accuracy_score(y_test, pred_knn))
print("SVM Accuracy:",
    accuracy_score(y_test, pred_svm))
print("RF Accuracy:",
    accuracy_score(y_test, pred_rf))




print("KNN Confusion Matrix:")
print(confusion_matrix(y_test, pred_knn, labels=top_classes))

print("SVM Confusion Matrix:")
print(confusion_matrix(y_test, pred_svm, labels=top_classes))

print("RF Confusion Matrix:")
print(confusion_matrix(y_test, pred_rf, labels=top_classes))


print("KNN Train:", knn.score(X_train, y_train))
print("KNN Test :", knn.score(X_test, y_test))

print("SVM Train:", svm.score(X_train, y_train))
print("SVM Test :", svm.score(X_test, y_test))

print("RF Train:", rf.score(X_train, y_train))
print("RF Test :", rf.score(X_test, y_test))


print("KNN Report:")
print(classification_report(y_test, pred_knn, labels=top_classes))

print("SVM Report:")
print(classification_report(y_test, pred_svm, labels=top_classes))

print("RF Report:")
print(classification_report(y_test, pred_rf, labels=top_classes))

wrong = np.where(pred_rf != y_test)[0]

print("오분류 개수:", len(wrong))

if len(wrong) > 0:
    print("예시 인덱스:", wrong[0])

if len(wrong) > 0:
    idx = wrong[0]

    img = X_test[idx].reshape(IMAGE_SIZE, IMAGE_SIZE)

    img_big = cv2.resize(
        img,
        None,
        fx=10,
        fy=10,
        interpolation=cv2.INTER_NEAREST
    )

    print("정답:", y_test[idx])
    print("예측:", pred_rf[idx])

    cv2.imshow("wrong sample", (img_big * 255).astype("uint8"))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
