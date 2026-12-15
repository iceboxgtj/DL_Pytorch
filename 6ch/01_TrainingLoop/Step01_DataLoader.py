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
loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
for i, (images, labels) in enumerate(loader):
    print(i + 1, images.shape, labels.shape)
