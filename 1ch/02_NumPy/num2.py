import numpy as np

image = np.array([[1, 2],
                  [3, 4]])

flattened = image.reshape(-1)

print("원본 shape:", image.shape)
print("Flatten shape:", flattened.shape)
print("Flatten:", flattened)

restored = flattened.reshape((2, 2))

print("복원 shape:", restored.shape)
print("복원:")
print(restored)
print("\n동일?", np.array_equal(image,restored))
