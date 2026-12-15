import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()
        self.conv = nn.Conv2d(1, 16, kernel_size=3) # 28 이미지 입력
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(16 * 26 * 26, num_classes) # 패딩이 없으니 26
    
    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x


# 클래스 개수
num_classes = 8

# 1. 모델 생성
model = SimpleCNN(num_classes)

# 2. 더미 입력 테스트
print("=== 더미 입력 테스트 ===")

dummy_input = torch.randn(1, 1, 28, 28)
output = model(dummy_input)

print(f"출력 shape: {output.shape}")


# 3. 실제 배치 테스트 (더미 데이터)
print("\n=== 더미 배치 테스트 ===")

batch_size = 32

images = torch.randn(batch_size, 1, 28, 28)
labels = torch.randint(0, num_classes, (batch_size,)) # 0~num_classes까지 batch_size만큼

print(f"입력 shape: {images.shape}")
print(f"레이블 shape: {labels.shape}")

model.eval()

with torch.no_grad():
    outputs = model(images)

print(f"출력 shape: {outputs.shape}")


# 4. Loss 계산 테스트
print("\n=== Loss 계산 테스트 ===")

criterion = nn.CrossEntropyLoss()

loss = criterion(outputs, labels)

print(f"Loss: {loss.item():.4f}")

print("\n")
