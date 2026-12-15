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
