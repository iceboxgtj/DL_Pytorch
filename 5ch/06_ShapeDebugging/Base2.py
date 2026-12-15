# PDF 116–118 | 의도적 오류
# 의도적으로 RuntimeError를 발생시키는 실습입니다.
import torch
import torch.nn as nn

class WrongCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        # 오류: Pool 후 크기는 14x14인데 28x28로 계산함
        self.fc = nn.Linear(16 * 28 * 28, 9)
    def forward(self, x):
        x = self.conv(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x
if __name__ == "__main__":
    model = WrongCNN()
    x = torch.randn(4, 1, 28, 28)
    output = model(x) # RuntimeError 발생!
