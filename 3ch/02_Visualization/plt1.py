from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# 데이터 로드
df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")

# 첫 번째 웨이퍼 선택
wafer = df['waferMap'].iloc[0]
label = df['failureType'].iloc[0]

# 시각화
plt.imshow(wafer, cmap='gray', vmin=0, vmax=2, interpolation="nearest")
plt.title(str(label))
plt.colorbar()
plt.show()
