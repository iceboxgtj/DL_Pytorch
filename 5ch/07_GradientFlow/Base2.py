# PDF 137 | Gradient
import torch
import torch.nn as nn
import torch.optim as optim

model = nn.Linear(10, 5)
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Forward pass
x = torch.randn(3, 10)
y = torch.randn(3, 5)
output = model(x)
loss = criterion(output, y)

# Backward pass
optimizer.zero_grad()
loss.backward()

# Gradient 확인
for name, param in model.named_parameters():
    if param.grad is not None:
        print(f"{name} gradient mean: {param.grad.mean().item():.6f} 끝")
    else:
        print(f"{name}: No gradient!")
