from pathlib import Path
import os
from torch.utils.data import Dataset, DataLoader

import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt

import torch.optim as optim

import random
# =========================
# 랜덤 시드 고정
# =========================
seed = 42

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

# 데이터 로드
# 저장소 최상위 공통 데이터 (신뢰할 수 있는 PKL만 사용)
data_path = Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl"
if not data_path.is_file():
    raise FileNotFoundError(f"공통 데이터 파일을 복사하세요: {data_path}")
torch.manual_seed(42)
torch.set_num_threads(min(4, torch.get_num_threads()))
df = pd.read_pickle(data_path)

# 웨이퍼 맵 크기 통일
def resize_wafer(image):
    return cv2.resize(image, (28, 28), interpolation=cv2.INTER_NEAREST)

# 라벨 정리
def normalize_label(x):
    while isinstance(x, (list, tuple, np.ndarray)):
        if len(x) == 0:
            return None
        x = x[0]
    if pd.isna(x):
        return None
    return str(x)

# 전처리 적용
df["waferMap_resized"] = df["waferMap"].apply(resize_wafer)
df["waferMap_norm"] = df["waferMap_resized"].apply(lambda x: x.astype(np.float32) / 2.0)
df["failureTypeName"] = df["failureType"].apply(normalize_label)

# 결측 제거
df = df.dropna(subset=["failureTypeName"]).reset_index(drop=True)

# 입력 데이터 준비
X = np.stack(df["waferMap_norm"].values)

# 문자열 라벨 준비
y = df["failureTypeName"].values

le = LabelEncoder()
y_encoded = le.fit_transform(y)

# train / val 분리
X_train, X_val, y_train_raw, y_val_raw = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# 같은 라벨 매핑 적용
y_train = le.transform(y_train_raw)
y_val = le.transform(y_val_raw)

# numpy -> tensor 변환
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32)

# CNN 입력 형태로 채널 차원 추가
X_train_tensor = X_train_tensor.unsqueeze(1)
X_val_tensor = X_val_tensor.unsqueeze(1)

# 라벨 tensor 변환
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
y_val_tensor = torch.tensor(y_val, dtype=torch.long)

class WaferDataset(Dataset):
    def __init__(self, wafer_maps, labels, transform=None):
        self.wafer_maps = wafer_maps
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.wafer_maps)

    def __getitem__(self, idx):
        wafer = self.wafer_maps[idx]
        label = self.labels[idx]

        if self.transform is not None:
            wafer = self.transform(wafer)

        return wafer, label

# Dataset 생성
train_dataset = WaferDataset(X_train_tensor, y_train_tensor)
val_dataset = WaferDataset(X_val_tensor, y_val_tensor)

# DataLoader 생성
train_loader = DataLoader(
    train_dataset,
    batch_size=512,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=512,
    shuffle=False,
    num_workers=0
)
def train_model(ch1, ch2):
    torch.manual_seed(42)
    class GoodCNN(nn.Module):
        def __init__(self, num_classes,ch1,ch2):
            super().__init__()
            self.conv1 = nn.Conv2d(1, ch1, kernel_size=3,padding=1) 
            self.conv2 = nn.Conv2d(ch1, ch2, kernel_size=3,padding=1)
            
            
            self.pool = nn.MaxPool2d(2)        #  추가
            self.relu = nn.ReLU()              #  추가

            self.bn1 = nn.BatchNorm2d(ch1)     #  추가 
            self.bn2 = nn.BatchNorm2d(ch2)     #  추가 
            
            self.dropout = nn.Dropout(0.5)    #  추가 

            self.global_pool = nn.AdaptiveAvgPool2d((1,1)) #추가
            
            self.fc = nn.Linear(ch2 , num_classes)  #  수정

        def forward(self, x):
            x = self.relu(self.bn1(self.conv1(x))) # BatchNorm 적용
        
            x = self.pool(x)

            x = self.relu(self.bn2(self.conv2(x)))
        
            x = self.pool(x)
                      
            
            x = self.global_pool(x)
            
            
            x = x.view(x.size(0), -1)
            x = self.dropout(x)   # Dropout 적용
            x = self.fc(x)
            return x


    num_classes = len(le.classes_)
    model = GoodCNN(num_classes,ch1,ch2)

    # 배치 하나만 꺼내서 에러 확인
    images, labels = next(iter(train_loader))

    print("입력 shape:", images.shape)

    try:
        outputs = model(images)
        print("출력 shape:", outputs.shape)
    except Exception as e:
        print("\n에러 발생!")
        print(type(e).__name__ + ":", e)

    from sklearn.utils.class_weight import compute_class_weight 
    classes = np.unique(y_train)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )


    class_weights = torch.tensor(class_weights, dtype=torch.float32) #추가 
    # 기본 비교에서는 일반 CE를 사용합니다. 가중치 실습은 별도 파일 참조.
    criterion = nn.CrossEntropyLoss()

    
    
    # Optimizer
    optimizer = optim.Adam(
         model.parameters(),
            lr=0.001
        )
    



    # loss 저장 리스트
    train_losses = []
    val_losses = []
    num_epochs = int(os.environ.get("DL_EPOCHS", "30"))

    for epoch in range(num_epochs):

        running_loss = 0.0

        running_loss_weight = 0.0
        train_correct = 0
        train_total = 0
        # 학습 모드
        model.train()


        for images, labels in train_loader:

            # gradient 초기화
            optimizer.zero_grad()

            # forward
            outputs = model(images)

            # loss 계산
            loss = criterion(outputs, labels)

            # backward
            loss.backward()

            # 가중치 업데이트
            optimizer.step()

            batch_weight = labels.numel() if criterion.weight is None else criterion.weight[labels].sum().item()

            running_loss += loss.item() * batch_weight

            running_loss_weight += batch_weight

            # 예측값 계산 (가장 높은 확률의 클래스 선택)
            preds = torch.argmax(outputs, dim=1) #output.shape는 [32,8] dim = 0은 배치크기
            
            # 정확도 계산
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
            #total = len(train_loader.dataset) <- 이렇게 할 수도 있으나 위의 방식을 더 많이 사용함
        

        train_loss = running_loss / running_loss_weight
        train_acc = train_correct / train_total

        train_losses.append(train_loss)

        # 검증단계
        model.eval()

        val_running_loss = 0.0

        val_running_loss_weight = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                outputs = model(images)
                loss = criterion(outputs, labels)

                batch_weight = labels.numel() if criterion.weight is None else criterion.weight[labels].sum().item()

                val_running_loss += loss.item() * batch_weight

                val_running_loss_weight += batch_weight

                preds = torch.argmax(outputs, dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_running_loss / val_running_loss_weight
        val_acc = val_correct / val_total

        val_losses.append(val_loss)

        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
        )

    # =========================
    # Loss 시각화
    # =========================
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, marker='o', label='Train Loss')
    plt.plot(val_losses, marker='s', label='Validation Loss')

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Training and Validation Loss {ch1} {ch2}")
    plt.legend()
    plt.grid(True)


train_model(16,32)    
train_model(32,64)    
    
plt.show()

# 큰 FC는 과적합 위험을 높일 수 있습니다. 실제 검증 곡선으로 확인하세요.
