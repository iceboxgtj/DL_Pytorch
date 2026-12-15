import torch
import torch.nn as nn

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 16, 3)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(16 * 13 * 13, 10)

    def forward(self, x):
        print("Input:", x.shape)
        x = self.conv(x)
        print("Conv:", x.shape)
        x = self.relu(x)
        x = self.pool(x)
        print("Pool:", x.shape)
        x = self.flatten(x)
        print("Flatten:", x.shape)
        x = self.fc(x)
        print("Output:", x.shape)
        return x

model = SimpleCNN()
model(torch.rand(32, 1, 28, 28))
