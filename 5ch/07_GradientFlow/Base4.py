# PDF 141–142 | 가중치 변화
import torch
import torch.nn as nn
import torch.optim as optim

class CompareCNN(nn.Module):
    def __init__(self):
        super(CompareCNN, self).__init__()
        self.fc = nn.Linear(10, 2)

    def forward(self, x):
        return self.fc(x)

if __name__ == "__main__":
    model = CompareCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1)

    x = torch.randn(5, 10)
    target = torch.randint(0, 2, (5,))

    # 업데이트 전 가중치 저장
    before = model.fc.weight.detach().clone()

    # Forward & Backward
    output = model(x)
    loss = criterion(output, target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # 업데이트 후 가중치
    after = model.fc.weight.detach()

    # 변화량 계산
    diff = torch.sum(torch.abs(before - after)).item()
    print(f"Weight changed: {diff:.12f}")

    if diff > 0:
        print(f"학습이 정상적으로 진행되었습니다! {diff}")
    else:
        print("가중치가 변하지 않았습니다. 설정을 확인하세요.")
