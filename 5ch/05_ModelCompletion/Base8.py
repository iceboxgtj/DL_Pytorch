# PDF 101 | Forward 단계별 출력
import torch
import torch.nn as nn

class WaferCNN(nn.Module):
    def __init__(self, num_classes=9):
        super(WaferCNN, self).__init__()
        
        # Feature extraction layers
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        # Flatten layer
        self.flatten = nn.Flatten()
        
        # Classification layer
        self.classifier = nn.Linear(32 * 7 * 7, num_classes)
    def forward(self, x):
        print("Input:", x.shape)
        x = self.features(x)
        print("Features:", x.shape)
        x = self.flatten(x)
        print("Flatten:", x.shape)
        x = self.classifier(x)
        print("Classifier:", x.shape)
        return x


model = WaferCNN()
model(torch.randn(4, 1, 28, 28))
