from pathlib import Path
import numpy as np
import pandas as pd
import cv2

# 데이터 불러오기
df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")

def resize_wafer(image):
    
    return cv2.resize(image, (28, 28), interpolation=cv2.INTER_NEAREST) 
# interpolation=cv2.INTER_NEAREST 사이즈 보정중 0,1,2 값만 들어가게하는 옵션
# 이 옵션은 가까운 픽셀을 복사를 하고 섞지는 않는다

# 전체 데이터에 적용
df['waferMap_resized'] = df['waferMap'].apply(resize_wafer)

image = df['waferMap_resized'].iloc[0]

print("최소값:", np.min(image))
print("최대값:", np.max(image))

for i in range(len(df)):
    if 'Center' in str(df['failureType'].iloc[i]):
        image = df['waferMap_resized'].iloc[i]
        print("index:", i)
        print("label:", df['failureType'].iloc[i])
        print("unique:", np.unique(image))
        print("min:", np.min(image))
        print("max:", np.max(image))
        break
