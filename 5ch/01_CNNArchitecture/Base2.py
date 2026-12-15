# PDF 17–19 | 더미 Forward 및 파라미터
import torch
import torch.nn as nn

class WaferCNN(nn.Module):
    def __init__(self, num_classes=9):
        super().__init__()        
        # Feature Extraction 단계
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Flatten 레이어
        self.flatten = nn.Flatten()

        # Classification 단계
        self.classifier = nn.Linear(32 * 7 * 7, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.flatten(x)
        x = self.classifier(x)
        return x

if __name__ == "__main__":
    # 모델 인스턴스 생성
    model = WaferCNN(num_classes=9)

    # 더미 입력 데이터 생성 (배치 4개)
    dummy_input = torch.randn(4, 1, 28, 28)

    # 순전파 실행
    output = model(dummy_input)

    # 결과 출력
    print("Input shape :", dummy_input.shape)   # (4, 1, 28, 28)
    print("Output shape:", output.shape)        # (4, 9)

    # 총 파라미터 개수 계산
    total_params = sum(p.numel() for p in model.parameters())
    print("Total parameters:", total_params)
