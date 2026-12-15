from pathlib import Path
import torch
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

# 데이터프레임에서 첫 번째 이미지 가져오기
image = df['waferMap_norm'].iloc[0]

# 채널 차원 추가
image = np.expand_dims(image, axis=0) 
# axis=0 0번위치에 차원을 추가해라 즉 맨앞에 차원 추가
#만약 1,28,28이 나인 3,28,28 이렇게 하고 싶마년 stack으로 쌓던지 아니면 repeat로 3번 image = np.repeat(image, 3, axis=0)
print("채널 추가 후 shape:", image.shape)

# Tensor 변환
tensor = torch.tensor(image, dtype=torch.float32)
print("Tensor shape:", tensor.shape)
print("Tensor dtype:", tensor.dtype)

batch = torch.unsqueeze(tensor, dim=0)
#np.expand_dims → torch.unsqueeze
#np.squeeze → torch.squeeze
print("배치 포함 shape:", batch.shape)
