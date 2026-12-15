import torch

# 28×28 이미지 생성 (배치 크기 1)
x = torch.rand((1, 1, 28, 28))

# Flatten 수행
x = x.view(1, -1) # 784대신 -1을 넣으면 자동계산

print(x.shape)  # torch.Size([1, 784])
