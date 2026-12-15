from pathlib import Path
import pandas as pd

# LSWMD.pkl 파일 로드
df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")

# 로드 완료 메시지
print("데이터 로딩 완료!")
