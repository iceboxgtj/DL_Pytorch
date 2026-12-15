import numpy as np
import platform

print(platform.architecture())

img = np.array([
    [0, 255],
    [128, 64]
])

print(img)
print("shape:", img.shape)
print("dtype:", img.dtype)
