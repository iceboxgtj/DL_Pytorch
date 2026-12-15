import numpy as np

arr = np.array([1,2,3,4,5,6])

reshape = arr.reshape((2,3))

print(f"원본의 Shape {arr.shape}")
print()
print(f"변경된것의 Shape {reshape.shape}")
print()
print("### 실제 데이터 배열 ####")
print(f"원본 {arr}")
print(f"바뀐것 {reshape}")
