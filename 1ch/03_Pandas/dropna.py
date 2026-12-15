import pandas as pd
df = pd.DataFrame({"score": [90, None, 85]})
print(df.dropna())
