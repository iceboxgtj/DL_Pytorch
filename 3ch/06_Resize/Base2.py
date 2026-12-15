from pathlib import Path
import cv2
import numpy as np
import pandas as pd

# 데이터 불러오기
df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")


# 첫 번째 이미지 가져오기
image = df['waferMap'].iloc[0]

# 28x28로 크기 변환
resized = cv2.resize(image, (28, 28), interpolation=cv2.INTER_NEAREST)

# 결과 확인
print("원본 shape:", image.shape)
print("변환 shape:", resized.shape)
