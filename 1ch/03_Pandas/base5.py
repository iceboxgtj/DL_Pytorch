from pathlib import Path
import pandas as pd

data = {
    "a": [1, 2],
    "b": [3, 4]
}

df = pd.DataFrame(data)
df.to_pickle(Path(__file__).with_name("sample.pkl"))


df = pd.read_pickle(Path(__file__).with_name("sample.pkl"))
print(df)
