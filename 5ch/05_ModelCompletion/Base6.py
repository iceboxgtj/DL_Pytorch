# PDF 103 | 학습 출력 Loss 단독 (업데이트 없음)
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
    labels = torch.tensor([2, 0, 3, 1])
    logits = model(torch.randn(4, 1, 28, 28))
    loss = nn.CrossEntropyLoss()(logits, labels)
    print("Loss:", loss.item())
