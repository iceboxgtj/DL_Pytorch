# PDF 166 | no_grad
import torch
import torch.nn as nn

class TestCNN(nn.Module):
    def __init__(self):
        super(TestCNN, self).__init__()
        self.fc = nn.Linear(100, 10)

    def forward(self, x):
        return self.fc(x)

if __name__ == "__main__":
    model = TestCNN()
    x = torch.randn(32, 100)

    with torch.no_grad():
        output = model(x)

    print("Output shape:", output.shape)
