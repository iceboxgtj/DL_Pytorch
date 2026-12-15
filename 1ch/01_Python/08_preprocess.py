import pandas as pd
from pathlib import Path
path = Path(__file__).with_name("data.csv")
pd.DataFrame({"score": [90, None, 85]}).to_csv(path, index=False)
df = pd.read_csv(path)
print(df.shape)
df = df.dropna()
df["score"] = df["score"].astype(float)
print(df.head())
