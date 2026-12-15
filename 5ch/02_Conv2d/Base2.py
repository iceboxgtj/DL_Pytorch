# PDF 36–39 | 파라미터 통합 비교
import torch
import torch.nn as nn

class ConvTest(nn.Module):
    def __init__(self):
        super(ConvTest, self).__init__()

        # padding 없는 경우
        self.conv_no_padding = nn.Conv2d(
            1, 4, kernel_size=3, 
            padding=0, stride=1
        )

        # padding 있는 경우
        self.conv_with_padding = nn.Conv2d(
            1, 4, kernel_size=3, 
            padding=1, stride=1
        )

        # stride=2인 경우
        self.conv_stride2 = nn.Conv2d(
            1, 4, kernel_size=3, 
            padding=1, stride=2
        )
    def forward(self, x):
        out1 = self.conv_no_padding(x)
        out2 = self.conv_with_padding(x)
        out3 = self.conv_stride2(x)
        return out1, out2, out3

if __name__ == "__main__":
    # 모델 생성
    model = ConvTest()

    # 더미 입력: 배치 1, 채널 1, 28x28 이미지
    dummy_input = torch.randn(1, 1, 28, 28)

    # 순전파 수행
    out1, out2, out3 = model(dummy_input)

    # 결과 출력
    print("Input shape:", dummy_input.shape)
    # torch.Size([1, 1, 28, 28])

    print("No padding output shape:", out1.shape)
    # torch.Size([1, 4, 26, 26])

    print("With padding output shape:", out2.shape)
    # torch.Size([1, 4, 28, 28])

    print("Stride=2 output shape:", out3.shape)
    # torch.Size([1, 4, 14, 14])

    # 전체 파라미터 수 계산

    for pp in model.parameters() :
        print(pp.numel())



    total_params = sum(p.numel() for p in model.parameters())
    print("Total parameters:", total_params)
