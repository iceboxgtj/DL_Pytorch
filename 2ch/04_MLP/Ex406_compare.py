import torch
import torch.nn as nn
import torch.optim as optim

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
       # print(f"Input shape: {x.shape}")

        x = self.fc1(x)
        #print(f"After fc1: {x.shape}")

        x = torch.relu(x)
        #print(f"After ReLU: {x.shape}")

        x = self.fc2(x)
        #print(f"After fc2: {x.shape}")

        return x

class SimpleCNN(nn.Module): #이부분은 나중에 수정할것!
    def __init__(self):
        super().__init__()

        # 합성곱 레이어들
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)  # 3은 RGB3채널 16은 16->32->64... 등 초기에는 16(간단한특징) 뒤로갈수록 높인다
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        #입력채널 3-> 16 2단계 입력채널 16-> 32 (이렇게 32특성으로 나옴 8X8은 pool을 통해 32X32가 2번 줄어들어 나옴)

        # 풀링 레이어
        self.pool = nn.MaxPool2d(2, 2) # 가장 큰 특징만 남기는 연산 이미지를 절반으로 축소

        # 완전 연결 레이어
       # self.fc1 = nn.Linear(32 * 8 * 8, 128)
        self.fc1 = nn.Linear(32 * 7  * 7, 128) # 28/ 2 => 14 /2 => 7
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # Conv -> ReLU -> Pool 반복
        x = self.pool(torch.relu(self.conv1(x)))  #입력이미지 28X28 -> 14X14
        x = self.pool(torch.relu(self.conv2(x)))  #입력이미지 14X14 -> 7X7로 변경

        # Flatten
        x = x.view(-1, 32 * 7 * 7)

        # Fully Connected
        x = torch.relu(self.fc1(x)) #아래처럼 풀어쓰는거와 동일
        #x = self.fc1(x)
        #x = torch.relu(x)

        x = self.fc2(x)

        return x


# 입력 데이터: 배치 크기 32, 특성 784개
x = torch.rand((32, 784)) # 28X28 

# 레이블: 0부터 9까지의 정수 (10개 클래스)
y = torch.randint(0, 10, (32,))



model = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

model_M =  SimpleMLP()
model_C =  SimpleCNN()

# 손실 함수 정의
criterion = nn.CrossEntropyLoss()

# 옵티마이저 정의
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

def train_model(model):
    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    # CNN이면 4D로 변환
    if isinstance(model, SimpleCNN):
        input_x = x.view(-1, 1, 28, 28)
    else:
        input_x = x

    epochs = 200
    for epoch in range(epochs):
        # Forward Pass: 예측 수행
        output = model(input_x)

        # Loss 계산
        loss = criterion(output, y)

        # Backward Pass: 그래디언트 계산
        optimizer.zero_grad() # 이전 그래디언트 초기화
        loss.backward() # 역전파 수행

        # 가중치 업데이트
        optimizer.step()
        if (epoch + 1) % 100 == 0:
            print(f"Loss: {loss.item():.4f}")


    with torch.no_grad():
        pred = model(input_x).argmax(dim=1)   # (32,)
        acc = (pred == y).float().mean().item()
        print("train acc:", acc)
        print("pred:", pred[:10].tolist())
        print("y   :", y[:10].tolist())   
    # 사실 이 부분은 아무 의미 없음 의미를 부여하자면 암기를 잘 했는지 정도
    # 랜던값을 입력해서 랜덤값을 맞추라는 거라.. 학습 데이터와 테스트 데이터를 분리 해도 의미없고
    # 단순 재미 삼아 잘 외웠는지 확인하는 정도...

train_model(model)
train_model(model_M)

train_model(model_C)
