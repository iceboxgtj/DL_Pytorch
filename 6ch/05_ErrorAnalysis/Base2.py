import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import os
import time

torch.manual_seed(42)
torch.set_num_threads(min(4, torch.get_num_threads()))
# 교재와 동일한 26x26 더미 데이터. 랜덤 라벨이므로 일반화 성능 실험에는 부적합.
X = torch.randn(500, 1, 26, 26)
y = torch.randint(0, 5, (500,))
train_dataset = TensorDataset(X[:400], y[:400])
val_dataset = TensorDataset(X[400:], y[400:])
class SimpleCNN(nn.Module):
    def __init__(self, channels=8):
        super().__init__()
        self.conv = nn.Conv2d(1, channels, 3)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(channels * 12 * 12, 5)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv(x)))
        x = x.view(x.size(0), -1)
        return self.fc(x)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
model = SimpleCNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

model.eval()
mis_images = []
mis_preds = []
mis_labels = []
with torch.no_grad():
    for inputs, labels in val_loader:
        preds = model(inputs).argmax(dim=1)
        for i in range(len(labels)):
            if preds[i] != labels[i]:
                mis_images.append(inputs[i].cpu())
                mis_preds.append(preds[i].item())
                mis_labels.append(labels[i].item())
print("Misclassified:", len(mis_images))
if not mis_images:
    print("No misclassified samples")
else:
    fig, axes = plt.subplots(3, 3, figsize=(8, 8))
    for ax in axes.flat:
        ax.axis("off")
    for i in range(min(9, len(mis_images))):
        ax = axes.flat[i]
        ax.imshow(mis_images[i].squeeze().numpy(), cmap="gray")
        ax.set_title(f"T:{mis_labels[i]} P:{mis_preds[i]}")
    plt.tight_layout()
    plt.show()
