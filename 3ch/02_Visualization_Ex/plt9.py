# 기존 2CH_Ex 추가 실습 (공통 데이터 경로 적용)
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 데이터 로드
df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")

import numpy as np

# 중첩 배열을 문자열 라벨로 변환 (빈 배열은 미라벨)
def normalize_label(_x):
    while isinstance(_x, (list, tuple, np.ndarray)):
        if isinstance(_x, np.ndarray) and _x.ndim == 0:
            _x = _x.item()
            continue
        if len(_x) == 0:
            return None
        _x = _x[0]
    if pd.isna(_x):
        return None
    return str(_x).strip() or None

df["failureTypeName"] = df["failureType"].apply(normalize_label)


# 문자열 정리
df["failureType_clean"] = df["failureTypeName"]

# none / None 제거
defect_df = df[df["failureTypeName"].notna() & df["failureTypeName"].ne("none")]

# 고유 결함 클래스 4개 선택
classes = defect_df["failureType_clean"].dropna().unique()[:4]

plt.figure(figsize=(10,8))

for i, cls in enumerate(classes):
    
    sample = defect_df[defect_df["failureType_clean"] == cls].iloc[0]
    wafer = sample["waferMap"]

    # 결함 마스크
    mask = wafer > 1
    ys, xs = np.where(mask)

    plt.subplot(2,2,i+1)
    plt.imshow(wafer, cmap='gray', vmin=0, vmax=2, interpolation="nearest")

    if len(xs) > 0:
        cy = ys.mean()
        cx = xs.mean()
        print(f"{cls}: center=({cx:.2f}, {cy:.2f})")
        plt.scatter(cx, cy,c='red', s=100) # x, y , color , size

    plt.title(f"{cls} - Center")
    plt.axis("off")

plt.tight_layout()
plt.show()
