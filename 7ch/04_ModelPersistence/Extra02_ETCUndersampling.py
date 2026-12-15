# 7강 8단원 | PPT 277–298 | 종합 학습 평가 저장
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path

torch.manual_seed(42)
torch.set_num_threads(min(4, torch.get_num_threads()))

import pandas as pd
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'LSWMD.pkl'

def normalize_label(x):
    while isinstance(x, (list, tuple, np.ndarray)):
        if len(x) == 0:
            return None
        x = x[0]
    if pd.isna(x):
        return None
    return str(x).strip() or None

def preprocess(image):
    return cv2.resize(np.asarray(image, dtype=np.float32), (28, 28), interpolation=cv2.INTER_NEAREST) / 2.0

def load_data():
    if not DATA.exists():
        raise FileNotFoundError(f'공통 데이터 필요: {DATA}')
    # 신뢰할 수 있는 수업용 PKL만 사용합니다.
    df = pd.read_pickle(DATA)
    labels = df['failureType'].apply(normalize_label)
    valid = labels.notna()
    # 기존 ETC 체크포인트의 고정 라벨 정의
    labels = labels.replace(['Scratch', 'Donut', 'Near-full'], 'ETC')
    X = np.stack([preprocess(im) for im in df.loc[valid, 'waferMap']])
    le = LabelEncoder()
    y = le.fit_transform(labels[valid])
    ids = np.arange(len(y))
    train, val = train_test_split(ids, test_size=0.2, random_state=42, stratify=y)
    assert not set(train) & set(val)
    X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
    y = torch.tensor(y, dtype=torch.long)
    return X[train], y[train], X[val], y[val], list(le.classes_)

class CNN(nn.Module):
    def __init__(self, num_classes, bn=False, gap=False, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16) if bn else nn.Identity()
        self.bn2 = nn.BatchNorm2d(32) if bn else nn.Identity()
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1)) if gap else nn.Identity()
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(32 if gap else 32 * 7 * 7, num_classes)

    def features(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        return self.flatten(self.global_pool(x))

    def forward(self, x):
        return self.fc(self.dropout(self.features(x)))

def train_model(model, X, y, epochs=5):
    epochs = int(os.environ.get('DL_EPOCHS', epochs))
    loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(42))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    history = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        history.append(total_loss / len(y))
        print(f'Epoch {epoch+1}: {history[-1]:.4f}')
    return history

X_train, y_train, X_val, y_val, classes = load_data()
# Validation은 그대로 두고 train만 균형 조정합니다.
generator = torch.Generator().manual_seed(42)
counts = torch.bincount(y_train)
minimum = int(counts.min())
selected = []
for i in range(len(classes)):
    ids = torch.where(y_train == i)[0]
    selected.append(ids[torch.randperm(len(ids), generator=generator)[:minimum]])
selected = torch.cat(selected)
X_train, y_train = X_train[selected], y_train[selected]
print('Balanced train:', torch.bincount(y_train))
model = CNN(len(classes), bn=True, gap=True, dropout=.5)
losses = train_model(model, X_train, y_train, epochs=5)
model.eval()
with torch.no_grad():
    logits = torch.cat([model(x) for x in X_val.split(64)])
    probs = logits.softmax(dim=1)
    preds = probs.argmax(dim=1)
    confidence = probs.max(dim=1).values
    wrong = torch.where(preds != y_val)[0]
from sklearn.metrics import classification_report
print(classification_report(y_val,preds,labels=range(len(classes)),target_names=classes,zero_division=0))
path = ROOT / '7ch' / 'models' / 'generated' / 'wafer_etc.pth'
path.parent.mkdir(parents=True, exist_ok=True)
torch.save({'model_state_dict':model.state_dict(),'classes':classes,'etc_labels':['Scratch','Donut','Near-full']},path)
print(path)
