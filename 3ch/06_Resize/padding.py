from pathlib import Path
import pandas as pd

# 모든 챕터가 공유하는 데이터 파일 (신뢰할 수 있는 PKL만 사용)
data_path = Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl"
df = pd.read_pickle(data_path)
import numpy as np
import matplotlib.pyplot as plt
image = df["waferMap"].iloc[0]
padded = np.pad(image, ((2, 2), (2, 2)), mode="constant", constant_values=0)
print("원본:", image.shape, "Padding:", padded.shape)
fig, axes = plt.subplots(1, 2)
for ax, arr, title in zip(axes, [image, padded], ["Original", "Padding"]):
    ax.imshow(arr, cmap="gray", vmin=0, vmax=2, interpolation="nearest")
    ax.set_title(title)
plt.show()
