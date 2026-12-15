from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import torch


# 데이터 로드
df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")


# wafer resize 함수
def resize_wafer(image):
    return cv2.resize(image, (28, 28), interpolation=cv2.INTER_NEAREST)


# 전체 데이터 적용
df['waferMap_resized'] = df['waferMap'].apply(resize_wafer)


# 정규화 (0~2 → 0~1)
df['waferMap_norm'] = df['waferMap_resized'].apply(lambda x: x.astype(np.float32) / 2.0)

print(df['waferMap_norm'].values[0])
# 모든 이미지를 numpy 배열로 스택
images = np.stack(df['waferMap_norm'].values)
print(images.shape)
# 채널 차원 추가 (axis=1은 두 번째 위치에 추가)
images = np.expand_dims(images, axis=1)
print(images.shape)

# Tensor 변환
tensors = torch.tensor(images, dtype=torch.float32)
print("전체 Tensor shape:", tensors.shape)
