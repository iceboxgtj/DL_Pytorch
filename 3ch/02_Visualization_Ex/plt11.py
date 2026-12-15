# 기존 2CH_Ex 추가 실습 (공통 데이터 경로 적용)
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")

wafer = df["waferMap"].iloc[0]

edge_v = np.abs(np.diff(wafer.astype(np.int16), axis=0))  # 위아래 비교
edge_h = np.abs(np.diff(wafer.astype(np.int16), axis=1))  # 좌우 비교

plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(wafer, cmap="gray", vmin=0, vmax=2, interpolation="nearest")
plt.title("Original")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(edge_v, cmap="gray", vmin=0, vmax=2, interpolation="nearest")
plt.title("diff axis=0")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(edge_h, cmap="gray", vmin=0, vmax=2, interpolation="nearest")
plt.title("diff axis=1")
plt.axis("off")
plt.savefig(Path(__file__).resolve().with_name("edge.png")) # 저장 할 수 도 있다
plt.show()
