from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# LSWMD.pkl 파일 로드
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


normal_sample = df[df['failureTypeName'] == 'none'].iloc[0]
defect_sample = df[df['failureTypeName'].notna() & df['failureTypeName'].ne('none')].iloc[0]

plt.figure(figsize=(8,4))

# 정상 샘플
plt.subplot(1,2,1) #1행 2열로 레이아웃을 만들고 1번에 그림 (plt는 1부터 시작)
plt.imshow(normal_sample['waferMap'], cmap='gray', vmin=0, vmax=2, interpolation="nearest")
plt.title(normal_sample['failureTypeName'])

# 불량 샘플
plt.subplot(1,2,2)
plt.imshow(defect_sample['waferMap'], cmap='gray', vmin=0, vmax=2, interpolation="nearest")
plt.title(defect_sample['failureTypeName'])

plt.show()
