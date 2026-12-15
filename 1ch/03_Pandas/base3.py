import pandas as pd

data = {
    "name": ["kim", "lee"],
    "score": [90, 85]
}

df = pd.DataFrame(data)
print(df["name"])
