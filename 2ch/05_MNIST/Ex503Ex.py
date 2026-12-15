from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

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

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(10): 
    total_loss = 0.0
    for images, labels in train_loader:
        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)

    average_loss = total_loss / len(train_dataset)  

    print(
        "epoch:", epoch + 1,
        "average loss:", average_loss  # loss=−log(p) 정답 확률 90% → loss 약 0.105 정답 확률 74% → loss 약 0.30 정답 확률 50% → loss 약 0.693
    )

torch.save(model.state_dict(), Path(__file__).resolve().parents[1] / "data" / "mnist_mlp.pth")
print("saved: mnist_mlp.pth")
