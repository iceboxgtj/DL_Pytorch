import numpy as np

data = np.array([10, 20, 30,
                  40, 50])

mean = np.mean(data)
std = np.std(data)

normalized = (data - mean) / std

print("정규화 결과:")
print(normalized)
print("\n검증:")
print("평균:", np.mean(normalized))
print("표준편차:", np.std(normalized))
