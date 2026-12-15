from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 데이터 로드
train_dataset = datasets.MNIST(
    root=str(Path(__file__).resolve().parents[1] / "data"),
    train=True,
    transform=transforms.ToTensor(),
    download=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

# 모델 만들기
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28*28, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

# 손실함수 + 옵티마이저
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 학습
for epoch in range(10):
    model.train()
    for images, labels in train_loader:

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print("epoch:", epoch, "loss:", loss.item())


# 정확도 확인: 학습에 사용하지 않은 데이터
test_dataset = datasets.MNIST(root=str(Path(__file__).resolve().parents[1] / "data"), train=False, transform=transforms.ToTensor(), download=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
model.eval()
correct = 0
total = 0

with torch.no_grad():  # PyTorch는 기본적으로 모든 연산에 기울기를 추적하는데 이걸 끄고 함 이유는 loss.backward()이걸 할 일이 없기 때문에
    for images, labels in test_loader:

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print("Accuracy:", accuracy)
