# PDF 93–97 | Logits 단독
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
        x = self.features(x)
        x = self.flatten(x)
        x = self.classifier(x)
        return x

if __name__ == "__main__":
    model = WaferCNN()
    x = torch.randn(4, 1, 28, 28)
    logits = model(x)
    print(logits.shape)
    print(logits)
