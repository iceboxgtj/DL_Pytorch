import pandas as pd

data = {
    "waferId": [1, 2, 3],
    "label": ["A", "B", "A"]
}

df = pd.DataFrame(data)

print(df)
print(type(df))
