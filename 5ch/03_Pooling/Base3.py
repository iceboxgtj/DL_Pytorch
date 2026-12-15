# PDF 54–56 | Conv Pool
import torch
import torch.nn as nn

class ConvPoolModel(nn.Module):
    def __init__(self):
        super(ConvPoolModel, self).__init__()
        # 1채널 입력 → 8채널 출력, 3×3 필터
        self.conv = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        # 2×2 Max Pooling
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = self.conv(x) # 합성곱 적용
        x = self.pool(x) # Pooling 적용
        return x
if __name__ == "__main__":
    model = ConvPoolModel()
    x = torch.randn(1, 1, 28, 28)
    y = model(x)

    print("Input shape :", x.shape)
    print("Output shape:", y.shape)

    # 전체 파라미터 수 계산
    total_params = sum(p.numel() for p in model.parameters())
    print("Total parameters:", total_params)
