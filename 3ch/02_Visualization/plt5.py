from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")

wafer = df['waferMap'].iloc[25]

plt.imshow(wafer, cmap='gray', vmin=0, vmax=2, interpolation="nearest")
plt.title("Sample Index 25")
plt.xticks([])
plt.yticks([])
plt.show()
