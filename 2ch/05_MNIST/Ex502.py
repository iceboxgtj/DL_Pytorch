from pathlib import Path
from torchvision import datasets
from torchvision import transforms


train_dataset = datasets.MNIST(
    root=str(Path(__file__).resolve().parents[1] / "data"),
    train=True,
    transform=transforms.ToTensor(),
    download=True
)
image, label = train_dataset[0]
print(image.shape, image.dtype, label)
