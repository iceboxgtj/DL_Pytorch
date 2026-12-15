from pathlib import Path
import pandas as pd

# 데이터 로드
df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")


# 첫 번째 샘플의 결함 타입 확인
label = df['failureType'].iloc[0]

print("첫 번째 샘플 클래스:", label)

# 여러 샘플 확인
print("\n=== 처음 10개 샘플의 클래스 ===")
for i in range(min(10, len(df))):
    print(f"샘플 {i}: {df['failureType'].iloc[i]}")
