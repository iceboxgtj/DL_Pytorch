from pathlib import Path
import pandas as pd

folder = Path(__file__).resolve().parents[2] / "data"
source = folder / "LSWMD_Ori.pkl"
target = folder / "LSWMD_sample.pkl"
if not source.exists():
    raise SystemExit("선택 실습: data/LSWMD_Ori.pkl 원본을 먼저 준비하세요.")
df = pd.read_pickle(source)
df.sample(n=min(10000, len(df)), random_state=42).reset_index(drop=True).to_pickle(target)
print(target)
