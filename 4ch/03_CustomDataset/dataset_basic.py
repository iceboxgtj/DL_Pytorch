import torch
from torch.utils.data import Dataset
class WaferDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels
    def __len__(self):
        return len(self.images)
    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]
dataset = WaferDataset(torch.zeros(5, 1, 28, 28), torch.arange(5))
print(len(dataset))
print(dataset[0][0].shape, dataset[0][1])
