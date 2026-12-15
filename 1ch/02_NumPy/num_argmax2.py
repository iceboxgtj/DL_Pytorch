import numpy as np

arr = np.array([10, 50, 30])

print("최댓값의 인덱스:", np.argmax(arr))
print("최댓값:", arr[np.argmax(arr)])
