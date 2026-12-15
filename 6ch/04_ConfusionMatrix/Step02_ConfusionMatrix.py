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
all_preds = []
all_labels = []
with torch.no_grad():
    for inputs, labels in val_loader:
        outputs = model(inputs)
        all_preds.extend(outputs.argmax(dim=1).tolist())
        all_labels.extend(labels.tolist())
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
cm = confusion_matrix(all_labels, all_preds, labels=range(5))
print(cm)
ConfusionMatrixDisplay(cm, display_labels=range(5)).plot(cmap="Blues")
plt.show()
