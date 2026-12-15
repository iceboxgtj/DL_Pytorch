# PDF 51 | Downsampling
import torch
import torch.nn as nn

if __name__ == "__main__":
    # 28×28 크기의 입력 생성 (배치=1, 채널=1)
    x = torch.randn(1, 1, 28, 28)

    # kernel_size=2인 MaxPool2d 생성
    pool = nn.MaxPool2d(kernel_size=2)

    # Pooling 적용
    y = pool(x)

    print("Input shape :", x.shape)
    print("Output shape:", y.shape)
