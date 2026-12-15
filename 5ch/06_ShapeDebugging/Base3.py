# PDF 119–120 | 오류 수정
import torch
import torch.nn as nn

class CorrectCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        # Pool 후 크기 14x14
        self.fc = nn.Linear(16 * 14 * 14, 9)
    def forward(self, x):
        x = self.conv(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x
if __name__ == "__main__":
    model = CorrectCNN()
    x = torch.randn(4, 1, 28, 28)
    output = model(x) 
    print("Output shape:", output.shape)
