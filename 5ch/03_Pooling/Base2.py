# PDF 52 | Stride
import torch
import torch.nn as nn

if __name__ == "__main__":
    # 동일한 28×28 입력
    x = torch.randn(1, 1, 28, 28)

    # stride=1로 설정 (겹쳐서 이동)
    pool = nn.MaxPool2d(kernel_size=2, stride=1)

    # Pooling 적용
    y = pool(x)

    print("Input shape :", x.shape)
    print("Output shape:", y.shape)
