import numpy as np

def add(a, b):
    return a + b

def normalize(arr):
    return arr / 255.0

print(add(3, 5))
print(normalize(np.array([0, 128, 255])))
