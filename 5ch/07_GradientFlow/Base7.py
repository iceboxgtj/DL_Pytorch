# PDF 144 | Dead ReLU 비교
import torch
import torch.nn as nn

torch.manual_seed(42)
for activation in (nn.ReLU(), nn.LeakyReLU(0.01)):
    x = torch.tensor([-2.0, -1.0], requires_grad=True)
    activation(x).sum().backward()
    print(activation, x.grad)
