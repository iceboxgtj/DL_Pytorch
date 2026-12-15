# PDF 93–94 | 모델 및 Softmax 통합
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
    # 모델 생성
    model = WaferCNN(num_classes=9)

    # 더미 입력 데이터 생성
    x = torch.randn(4, 1, 28, 28)

    # Forward pass
    logits = model(x)
    print("Logits shape:", logits.shape)
    print("Logits : \n",logits)

    # Softmax로 확률 변환
    probs = torch.softmax(logits, dim=1)
    print("Probabilities shape:", probs.shape)
    print("Probabilities probs[0]:", probs[0])
    print("Logits[0]:", logits[0])

    # 전체 파라미터 개수 계산
    total_params = sum(p.numel() for p in model.parameters())
    print("Total parameters:", total_params)
