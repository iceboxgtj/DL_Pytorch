import time
import numpy as np
values = list(range(1000000))
arr = np.array(values)
start = time.perf_counter()
a = [v + 10 for v in values]
print("list:", time.perf_counter() - start)
start = time.perf_counter()
b = arr + 10
print("NumPy:", time.perf_counter() - start)
assert np.array_equal(a, b)
