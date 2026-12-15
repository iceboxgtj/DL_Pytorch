from pathlib import Path
import pandas as pd

data = {
  "name": ["kim", "lee"],
  "score": [90, 85]
}

df = pd.DataFrame(data)
print(df)
print(df.head())

# CSV 파일로 저장
df.to_csv(Path(__file__).with_name("sample.csv"), index=False)

df = pd.read_csv(Path(__file__).with_name("sample.csv"))
print(df.head())
