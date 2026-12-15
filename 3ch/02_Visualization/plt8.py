from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")

sizes = df['waferMap'].apply(lambda x: x.shape[0])

plt.hist(sizes, bins=20)
plt.title("Wafer Size Distribution")
plt.xlabel("Size")
plt.ylabel("Count")
plt.show()
