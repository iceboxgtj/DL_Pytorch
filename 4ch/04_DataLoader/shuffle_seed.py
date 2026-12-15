import torch
from torch.utils.data import DataLoader
for shuffle in (False, True):
    loader = DataLoader(torch.arange(12), batch_size=4, shuffle=shuffle,
                        generator=torch.Generator().manual_seed(42))
    print("shuffle:", shuffle)
    for epoch in range(2):
        print([x.tolist() for x in loader])
