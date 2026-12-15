import torch
from torch.utils.data import DataLoader
for drop in (False, True):
    loader = DataLoader(torch.arange(10), batch_size=4, drop_last=drop)
    print("drop_last:", drop, "batches:", [x.tolist() for x in loader])
