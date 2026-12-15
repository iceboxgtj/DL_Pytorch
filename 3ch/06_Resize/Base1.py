from pathlib import Path
import pandas as pd

# 데이터 불러오기
df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")
df = df.dropna()

# 처음 5개 이미지의 크기 확인
for i in range(min(5, len(df))):
    print(f"샘플 {i}: {df['waferMap'].iloc[i].shape}")
