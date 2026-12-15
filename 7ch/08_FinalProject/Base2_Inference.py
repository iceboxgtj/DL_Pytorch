# 7강 8단원 | PPT 291–293 | 기존 모델 추론 (독립 실행)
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

model_dir = Path(__file__).resolve().parents[1] / 'models'
path = model_dir / 'generated' / 'wafer_model.pth'
if not path.exists():
    path = model_dir / 'wafer_cnn_ori.pth'
print('Checkpoint:', path)
checkpoint = torch.load(path, map_location='cpu', weights_only=True)
classes = checkpoint['classes']
model = CNN(len(classes), bn=True, gap=True, dropout=.5)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
raw = pd.read_pickle(DATA)['waferMap'].iloc[0]
def predict_wafer(raw):
    x = torch.tensor(preprocess(raw)).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        p = model(x).softmax(1)[0]
    return classes[p.argmax().item()], p
name, p = predict_wafer(raw)
print(name, p)
plt.bar(classes,p); plt.xticks(rotation=45); plt.tight_layout(); plt.show()
