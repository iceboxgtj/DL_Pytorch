# PDF 98–99 | 파라미터
import torch
import torch.nn as nn

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv = nn.Conv2d(1, 8, kernel_size=3)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(8 * 26 * 26, 9)

    def forward(self, x):
        x = self.conv(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x

if __name__ == "__main__":
    model = SimpleCNN()
    total_params = sum(p.numel() for p in model.parameters())
    print("Total parameters:", total_params)
