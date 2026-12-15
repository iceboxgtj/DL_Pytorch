# 기존 2CH_Ex 추가 실습 (공통 데이터 경로 적용)
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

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


center_df = df[df["failureTypeName"] == "Center"].copy()

# shape 분포 확인 후 가장 흔한 shape 선택
if center_df.empty:
    raise SystemExit("Center 샘플이 없습니다.")

shapes = center_df["waferMap"].apply(lambda x: x.shape)
target_shape = Counter(shapes).most_common(1)[0][0]  # 가장 많이 등장한 shape

# target_shape만 필터링
maps = center_df[shapes == target_shape]["waferMap"].head(50).tolist()

stacked = np.stack(maps, axis=0)       # (N, H, W)
print("Stack shape:", stacked.shape)
mean_map = stacked.mean(axis=0)        # (H, W)

plt.imshow(mean_map, cmap="gray", vmin=0, vmax=2, interpolation="nearest")
plt.title(f"Center Mean Pattern {target_shape}")
plt.colorbar()
plt.show()
