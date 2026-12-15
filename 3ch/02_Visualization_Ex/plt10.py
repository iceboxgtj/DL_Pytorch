# 기존 2CH_Ex 추가 실습 (공통 데이터 경로 적용)
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")

wafer = df['waferMap'].iloc[1]
edge = np.abs(np.diff(wafer.astype(np.int16), axis=0))

plt.imshow(edge, cmap='gray', vmin=0, vmax=2, interpolation="nearest")
plt.title("Vertical Edge Approximation")
plt.show()
