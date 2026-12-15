from pathlib import Path
from torchvision import datasets

train_dataset = datasets.MNIST(
    root=str(Path(__file__).resolve().parents[1] / "data"),
    train=True,
    download=True
)

print(len(train_dataset))
print(train_dataset[0][0].size, train_dataset[0][1])
