# PDF 32 | Conv 기본
import torch
import torch.nn as nn

# 합성곱 레이어 정의
conv_layer = nn.Conv2d(
    in_channels=1,      # 흑백 이미지 입력
    out_channels=16,    # 16개 feature map 생성
    kernel_size=3,      # 3×3 필터 사용
    padding=1,          # 입력 크기 유지
    stride=1            # 한 칸씩 이동
)

# 예시 입력: 배치 1개, 채널 1개, 28×28 이미지
input_tensor = torch.randn(1, 1, 28, 28)

# 순전파 수행
output = conv_layer(input_tensor)

print(f"입력 크기: {input_tensor.shape}")
print(f"출력 크기: {output.shape}")
# 출력: torch.Size([1, 16, 28, 28])
