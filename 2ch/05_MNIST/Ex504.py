from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
root = Path(__file__).resolve().parents[1] / 'data'
dataset = datasets.MNIST(root=str(root), train=True, transform=transforms.ToTensor(), download=True)
loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=0)
images, labels = next(iter(loader))
print(images.shape, labels.shape)
