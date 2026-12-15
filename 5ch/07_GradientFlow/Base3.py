# PDF 138–139 | 1 step
import torch
import torch.nn as nn
import torch.optim as optim

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(8 * 14 * 14, 9)

    def forward(self, x):
        x = self.conv(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x

if __name__ == "__main__":
    model = SimpleCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)
        # 더미 데이터 생성
    x = torch.randn(4, 1, 28, 28)
    target = torch.randint(0, 9, (4,))

    # Forward pass
    output = model(x)
    loss = criterion(output, target)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()

    # Gradient 확인
    print(f"Loss: {loss.item():.4f}")
    for name, param in model.named_parameters():
        print(f"{name}")
        print(f"  grad mean : {param.grad.mean().item():.12f}")
        print("  grad abs mean :", param.grad.abs().mean().item())
        print("  grad min :", param.grad.min().item())
        print("  grad max :", param.grad.max().item())

    # 파라미터 업데이트
    optimizer.step()
