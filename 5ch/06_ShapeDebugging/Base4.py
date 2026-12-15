# PDF 122–124 | 채널 및 Padding 변경 / 크기 계산
import torch
import torch.nn as nn

torch.manual_seed(42)
def calc_conv_output(input_size, kernel, stride, padding):
    return (input_size + 2 * padding - kernel) // stride + 1

for channels in (16, 32):
    for padding in (0, 1):
        x = torch.randn(4, 1, 28, 28)
        x = nn.Conv2d(1, channels, 3, padding=padding)(x)
        expected = calc_conv_output(28, 3, 1, padding)
        assert x.shape[-1] == expected
        x = nn.MaxPool2d(2)(x)
        print(channels, padding, x.shape, x.flatten(1).shape)
