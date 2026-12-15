# PDF 145–146 | 절댓값 평균
import torch
import torch.nn as nn

class GradCheck(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(20, 10)
        self.fc2 = nn.Linear(10, 3)

    def forward(self, x):
        x = self.fc1(x)
        x = self.fc2(x)
        return x

if __name__ == "__main__":
    model = GradCheck()
    x = torch.randn(4, 20)
    target = torch.randint(0, 3, (4,))
    criterion = nn.CrossEntropyLoss()

    output = model(x)
    loss = criterion(output, target)
    loss.backward()
    # 각 레이어의 Gradient 절댓값 평균 출력
    for name, param in model.named_parameters():
        grad_abs_mean = param.grad.abs().mean().item()
        print(f"{name}: {grad_abs_mean:.12f}")

        if grad_abs_mean < 1e-7:
            print(f"Warning: {name} gradient is near zero (possible dead layer)")
