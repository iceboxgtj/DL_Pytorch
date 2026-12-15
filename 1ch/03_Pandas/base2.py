import pandas as pd

data = {
    "score": [90, 80, 85]
}

df = pd.DataFrame(data)
series = df["score"]

print(series)
print(type(series))
