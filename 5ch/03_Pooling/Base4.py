# PDF 59–60 | 요소 수 비교
import torch
import torch.nn as nn

if __name__ == "__main__":
    # 1채널 입력 → 16채널 출력
    conv = nn.Conv2d(1, 16, kernel_size=3, padding=1)
    x = torch.randn(1, 1, 28, 28)

    # 합성곱 적용
    out_no_pool = conv(x)

    # Pooling 적용
    pool = nn.MaxPool2d(2)
    out_pool = pool(out_no_pool)

    # 요소 개수 계산
    elements_before = out_no_pool.numel()
    elements_after = out_pool.numel()

    print("Feature map size before pooling:", out_no_pool.shape)
    print("Feature map size after pooling :", out_pool.shape)
    print("Elements before pooling:", elements_before)
    print("Elements after pooling :", elements_after)
