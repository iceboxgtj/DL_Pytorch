from pathlib import Path
import pandas as pd

# 모든 챕터가 공유하는 데이터 파일 (신뢰할 수 있는 PKL만 사용)
data_path = Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl"
df = pd.read_pickle(data_path)
print("waferMap 결측 수:", df["waferMap"].isnull().sum())
