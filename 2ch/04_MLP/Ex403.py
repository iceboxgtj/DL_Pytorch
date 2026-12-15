import torch

# 입력 데이터: 배치 크기 32, 특성 784개
x = torch.rand((32, 784))

# 레이블: 0부터 9까지의 정수 (10개 클래스)
y = torch.randint(0, 10, (32,))

print(f"입력 shape: {x.shape}") # torch.Size([32, 784])
print(f"레이블 shape: {y.shape}") # torch.Size([32])
