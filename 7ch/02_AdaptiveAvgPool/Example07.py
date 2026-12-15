# 7강 2단원 | PPT 70–74 | 최종 벡터 길이 비교
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path

torch.manual_seed(42)
torch.set_num_threads(min(4, torch.get_num_threads()))

class CNN(nn.Module):
    def __init__(self, num_classes, bn=False, gap=False, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16) if bn else nn.Identity()
        self.bn2 = nn.BatchNorm2d(32) if bn else nn.Identity()
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1)) if gap else nn.Identity()
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(32 if gap else 32 * 7 * 7, num_classes)

    def features(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        return self.flatten(self.global_pool(x))

    def forward(self, x):
        return self.fc(self.dropout(self.features(x)))

def train_model(model, X, y, epochs=5):
    epochs = int(os.environ.get('DL_EPOCHS', epochs))
    loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(42))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    history = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        history.append(total_loss / len(y))
        print(f'Epoch {epoch+1}: {history[-1]:.4f}')
    return history

x = torch.randn(1,1,28,28)
a = CNN(10); b = CNN(10,gap=True)
values = [a.features(x).shape[1], b.features(x).shape[1]]
print(values)
plt.bar(['Flatten','GAP'],values); plt.show()
