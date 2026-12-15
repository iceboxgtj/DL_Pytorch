import torch
import torch.nn as nn

# 합성곱 층 생성: 입력 1채널, 출력 1채널, 3×3 필터
conv = nn.Conv2d(1, 1, 3)

# 랜덤 입력 이미지 생성: 28×28 크기
x = torch.rand((1, 1, 28, 28))

# 합성곱 연산 수행
y = conv(x)

# 출력 크기 확인
print(y.shape)
# 출력: torch.Size([1, 1, 26, 26]) #쉽게 이해하면 28X28에 3X3이 몇 개 들어가는가
