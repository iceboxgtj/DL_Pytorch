import numpy as np

wafer = np.array([[0, 255],
                  [128, 64]])

print("원본:")
print(wafer)
print("dtype:", wafer.dtype)

normalized = wafer / 255.0

print("정규화 후:")
print(normalized)
print("dtype:", normalized.dtype)
print("범위:", normalized.min(),
      "~", normalized.max())
