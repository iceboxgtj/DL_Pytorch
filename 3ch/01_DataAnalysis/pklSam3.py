from pathlib import Path
import pandas as pd

# 데이터 로드
df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")


# 첫 번째 샘플의 waferMap 추출
wafer = df['waferMap'].iloc[0]

# 타입 확인
print("데이터 타입:", type(wafer))

# 배열 형태 확인
print("배열 shape:", wafer.shape)

# 배열 내용 일부 확인
print("\n배열 내용 (상위 5x5):")
print(wafer[:5, :5])
