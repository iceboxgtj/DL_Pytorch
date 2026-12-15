import numpy as np
import torch

arr = np.array([1.0, 2.0])
#arr = np.array([1.0,2.0], dtype=np.float32) 이렇게 하거나 
print(arr.dtype) # float64

x = torch.tensor(arr)
# x = torch.tensor(arr, dtype=torch.float32) 이렇게 하거나 
print(x.dtype) # torch.float64
