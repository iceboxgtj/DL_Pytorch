from pathlib import Path
import cv2
import numpy as np
import pandas as pd

# 데이터 불러오기
df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")


def resize_wafer(image):
    
    return cv2.resize(image, (28, 28), interpolation=cv2.INTER_NEAREST)

# 전체 데이터에 적용
df['waferMap_resized'] = df['waferMap'].apply(resize_wafer)

df['waferMap_norm'] = df['waferMap_resized'].apply(lambda x: x.astype(np.float32) / 2.0)

print(df['waferMap_norm'].iloc[25].shape)


image = df['waferMap_norm'].iloc[25]



print("정규화 후 최소값:", np.min(image))
print("정규화 후 최대값:", np.max(image))
