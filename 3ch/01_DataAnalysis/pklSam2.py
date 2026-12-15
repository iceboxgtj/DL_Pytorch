from pathlib import Path
import pandas as pd

# 1. 데이터 로드
df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")

# 2. 상위 5개 행 확인
print("=== 상위 5개 샘플 ===")
print(df.head())

# 3. 컬럼명 확인
print("\n=== 컬럼 목록 ===")
print(df.columns)

# 4. 데이터 개수 확인
print(f"\n전체 샘플 개수: {len(df)}")
