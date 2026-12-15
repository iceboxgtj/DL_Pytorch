# PDF 84 | Shape 추적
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
        print(f"입력: {x.shape}")
        x = self.conv(x)
        print(f"Conv1 후: {x.shape}")
        x = self.pool(x)
        print(f"Pool1 후: {x.shape}")
        x = self.flatten(x)
        print(f"Flatten 후: {x.shape}")
        x = self.fc(x)
        print(f"FC 후: {x.shape}")
        return x

if __name__ == "__main__":
    model = FCExample()
    x = torch.randn(4, 1, 28, 28)
    y = model(x)

    print("Input shape :", x.shape)
    print("Output shape:", y.shape) # Linear: 3136 * 9 + 9 

    total_params = sum(p.numel() for p in model.parameters())
    print("Total parameters:", total_params) #
