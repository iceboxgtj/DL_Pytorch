# PDF 75–78 | 통합
import torch
import torch.nn as nn

class FCExample(nn.Module):
    def __init__(self, num_classes=9):
        super().__init__()
        self.conv = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(16 * 14 * 14, num_classes)

    def forward(self, x):
        x = self.conv(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x


if __name__ == "__main__":
    model = FCExample()
    x = torch.randn(4, 1, 28, 28)
    y = model(x)

    print("Input shape :", x.shape)
    print("Output shape:", y.shape) # Linear: 3136 * 9 + 9 

    total_params = sum(p.numel() for p in model.parameters())
    print("Total parameters:", total_params) #
