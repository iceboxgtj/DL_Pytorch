import pandas as pd

data = {
    "a": [1, 2, 3],
    "b": [4, 5, 6]
}

df = pd.DataFrame(data)

print(f"df : \n{df}")
print(f"df.iloc[0]:\n{df.iloc[0]}")
print(f"df.iloc[1]:\n{df.iloc[1]}")
print(f"df.iloc[2]:\n{df.iloc[2]}")
