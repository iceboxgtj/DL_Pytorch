# PDF 111–114 | Shape 추적
import torch
import torch.nn as nn

class DebugCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(32 * 7 * 7, 9)
    def forward(self, x):
        print("Input:", x.shape)
        x = self.conv1(x)
        print("After conv1:", x.shape)
        x = self.pool(x)
        print("After pool1:", x.shape)
        x = self.conv2(x)
        print("After conv2:", x.shape)
        x = self.pool(x)
        print("After pool2:", x.shape)
        x = self.flatten(x)
        print("After flatten:", x.shape)
        x = self.fc(x)
        print("After fc:", x.shape)
        return x
if __name__ == "__main__":
    model = DebugCNN()
    x = torch.randn(4, 1, 28, 28)
    output = model(x)
