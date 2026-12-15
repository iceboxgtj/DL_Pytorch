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

# 결과 확인
print("변환된 첫 번째 이미지:", df['waferMap_resized'].iloc[0].shape)
print("전체 샘플 수:", len(df))

# 모든 resize된 이미지를 하나의 배열로 스택
images = np.stack(df['waferMap_resized'].values)

# 최종 배열 shape 확인
print("전체 배열 shape:", images.shape)
print("예: (샘플수, 28, 28)")

# 첫 번째 배치 시뮬레이션
batch_size = 32
first_batch = images[:batch_size]
print("첫 배치 shape:", first_batch.shape)
