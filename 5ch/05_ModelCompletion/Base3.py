# PDF 103 | 학습 추론 통합
import torch
import torch.nn as nn

class WaferCNN(nn.Module):
    def __init__(self, num_classes=9):
        super(WaferCNN, self).__init__()

        print(num_classes)
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(32 * 7 * 7, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.flatten(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    model = WaferCNN(num_classes=4)

    x = torch.randn(4, 1, 28, 28)
    labels = torch.tensor([2, 0, 3, 1])

    logits = model(x)

    print("=== 공통 출력 ===")
    print("Input shape:", x.shape)
    print("Logits shape:", logits.shape)
    print("Logits:")
    print(logits)

    print()

    print("=== 학습 단계 (Training) ===")
    criterion = nn.CrossEntropyLoss()
    loss = criterion(logits, labels)

    print("Labels:", labels)
    print("Loss:", loss.item())

    print()

    print("=== 추론 단계 (Inference) ===")
    probs = torch.softmax(logits, dim=1)
    pred = torch.argmax(logits, dim=1)

    print("Probabilities shape:", probs.shape)
    print("Probabilities:")
    print(probs)

    print()

    print("Predicted class:", pred)

    print()

    total_params = sum(p.numel() for p in model.parameters())
    print("Total parameters:", total_params)
