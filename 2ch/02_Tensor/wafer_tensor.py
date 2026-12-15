from pathlib import Path
import pandas as pd
import cv2
import torch
path = Path(__file__).resolve().parents[2] / '1ch' / 'data' / 'LSWMD.pkl'
if not path.exists():
    raise SystemExit('1ch/data/LSWMD.pkl 파일을 먼저 준비하세요.')
df = pd.read_pickle(path)  # 강사가 제공한 신뢰할 수 있는 파일만 사용
wafer = df['waferMap'].iloc[0]
wafer = cv2.resize(wafer, (28, 28), interpolation=cv2.INTER_NEAREST)
x = torch.tensor(wafer, dtype=torch.float32) / 2.0
print(x.shape)
x = x.view(1, 1, 28, 28)
print(x.shape)
