from pathlib import Path
from torch.utils.data import Dataset, DataLoader

import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import pandas as pd
import numpy as np
import cv2

# 데이터 로드
df = pd.read_pickle(Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl")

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
    return str(x).strip() or None

# 전처리 적용
df = df[df["waferMap"].apply(lambda x: isinstance(x, np.ndarray) and x.ndim == 2 and x.size > 0)].copy()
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
# 1. 먼저 train / test 분리
X_train, X_test, y_train_raw, y_test_raw = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded 
)


# 3. train / test 모두 같은 매핑으로 변환
y_train = le.transform(y_train_raw)
y_test = le.transform(y_test_raw) # 학습에 사용한 인코더로 변환 (미등록 클래스는 오류)

# numpy → tensor 변환
X_train_tensor = torch.tensor(
    X_train,
    dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
)

# CNN 입력 형태로 채널 차원 추가
X_train_tensor = X_train_tensor.unsqueeze(1)
X_test_tensor = X_test_tensor.unsqueeze(1)

# 라벨 tensor 변환 (중요: long 타입)
y_train_tensor = torch.tensor(
    y_train,
    dtype=torch.long
)

y_test_tensor = torch.tensor(
    y_test,
    dtype=torch.long
)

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
test_dataset = WaferDataset(X_test_tensor, y_test_tensor)

# DataLoader 생성
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)


import torch.nn as nn
class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv = nn.Conv2d(1, 16, 3)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(16 * 26 * 26, num_classes)
    def forward(self, x):
        return self.fc(self.flatten(self.relu(self.conv(x))))
model = SimpleCNN(len(le.classes_)).eval()
with torch.no_grad():
    print("더미 출력:", model(torch.randn(1, 1, 28, 28)).shape)
    for loader in (train_loader, test_loader):
        images, labels = next(iter(loader))
        outputs = model(images)
        assert outputs.shape == (len(labels), len(le.classes_))
        assert labels.dtype == torch.long and images.dtype == torch.float32
        loss = nn.CrossEntropyLoss()(outputs, labels)
        assert torch.isfinite(loss)
        print("입력:", images.shape, "출력:", outputs.shape, "Loss:", loss.item())
print("학습 전 검증 완료 (가중치 업데이트 없음)")
