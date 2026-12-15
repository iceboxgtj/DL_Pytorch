from pathlib import Path
import pandas as pd
import numpy as np

df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")
for i in range(30):
    wafer = df["waferMap"].iloc[i]
    defect_count = np.sum(wafer == 2)
    print(f"{i}Defect pixel count:", defect_count)
