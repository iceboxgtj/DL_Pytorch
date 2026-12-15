import torch
from torch.utils.data import DataLoader, TensorDataset
preds = torch.tensor([0, 1, 1, 0, 2, 2, 1])
labels = torch.tensor([0, 1, 0, 0, 2, 1, 1])
loader = DataLoader(TensorDataset(preds, labels), batch_size=3)
correct = 0
total = 0
for p, y in loader:
    correct += (p == y).sum().item()
    total += y.size(0)
    print(correct, total)
print("Accuracy:", correct / total)
