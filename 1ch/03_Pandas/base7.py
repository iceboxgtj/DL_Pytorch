from pathlib import Path
import pandas as pd

df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")
wafer_column = df["waferMap"]
print(wafer_column.head(1))
