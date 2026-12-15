from pathlib import Path
import numpy as np
import pandas as pd
import cv2

# 데이터 로드
df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")


# wafer resize 함수
def resize_wafer(image):
    return cv2.resize(image, (28, 28), interpolation=cv2.INTER_NEAREST)


# 전체 데이터 적용
df['waferMap_resized'] = df['waferMap'].apply(resize_wafer)


# 정규화 (0~2 → 0~1)
df['waferMap_norm'] = df['waferMap_resized'].apply(lambda x: x.astype(np.float32) / 2.0)


# 첫 번째 샘플 통계 비교
original_mean = np.mean(df['waferMap_resized'].iloc[25])
original_std = np.std(df['waferMap_resized'].iloc[25])

norm_mean = np.mean(df['waferMap_norm'].iloc[25])
norm_std = np.std(df['waferMap_norm'].iloc[25])


print("정규화 전 평균:", original_mean)
print("정규화 전 표준편차:", original_std)

print("정규화 후 평균:", norm_mean)
print("정규화 후 표준편차:", norm_std)
