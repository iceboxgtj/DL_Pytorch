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

#라벨 노말라이즈 하면서 None라는 결측치가 생기니 제거해야 한다
df = df.dropna(subset=["failureTypeName"]).reset_index(drop=True)

# 입력 데이터 준비
X = np.stack(df["waferMap_norm"].values)

# 라벨 데이터 준비
y = df["failureTypeName"].values

# 라벨 인코딩
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# 문자열 -> 숫자 매핑 생성
mapping = dict(
    zip(
        le.classes_,
        range(len(le.classes_))
    )
)

print("\n클래스 매핑:")
for cls, idx in mapping.items():
    print(f"{cls:12s} -> {idx}")

# 숫자 -> 문자열 역매핑
reverse_mapping = {
    v: k for k, v in mapping.items()
}

print("\n역매핑:")
print(reverse_mapping)

# 숫자를 다시 문자열로 변환
decoded = le.inverse_transform([0, 1, 2])

print("\n숫자 → 문자열 변환 예시:")
print(decoded)
# 인코딩된 라벨을 DataFrame에 추가
df["label"] = y_encoded

# 원본 라벨과 인코딩 결과 비교
print("\n원본 vs 인코딩 결과:")
print(df[["failureTypeName", "label"]].head(15))


# 각 클래스가 하나의 숫자로만 매핑되는지 검증
print("\n클래스 매핑 검증:")

for failure_type in df["failureTypeName"].unique():

    encoded_values = df[df["failureTypeName"] == failure_type]["label"].unique()
    # 이상한경우 Center -> [0 3 ] 이렇게 여러개가 나타남

    print(f"{failure_type:12s} -> {encoded_values}")
