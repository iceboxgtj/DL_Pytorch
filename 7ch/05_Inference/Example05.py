# 7강 5단원 | PPT 190–192 | 여러 단일 샘플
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

# 저장된 모델과 함께 클래스 순서를 복원합니다. 재학습하지 않습니다.
checkpoint = torch.load(ROOT / '7ch' / 'models' / 'wafer_cnn_ori.pth', map_location='cpu', weights_only=True)
classes = checkpoint['classes']
model = CNN(len(classes), bn=True, gap=True, dropout=.5)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
df = pd.read_pickle(DATA)
labels = df['failureType'].apply(normalize_label)
# 저장 모델이 알고 있는 라벨만 선택하되, 라벨 번호는 저장된 순서를 사용합니다.
valid = labels.isin(classes)
df = df.loc[valid].head(5)
X_val = torch.tensor(np.stack([preprocess(im) for im in df['waferMap']]), dtype=torch.float32).unsqueeze(1)
y_val = torch.tensor([classes.index(labels.loc[i]) for i in df.index], dtype=torch.long)
with torch.no_grad():
    logits = model(X_val)
    probs = logits.softmax(dim=1)
    preds = probs.argmax(dim=1)
for i in range(min(5,len(y_val))): print(i,classes[y_val[i]],classes[preds[i]])

fig, axes = plt.subplots(2,2)
for i, ax in enumerate(axes.flat):
    ax.imshow(X_val[i,0],cmap="gray")
    ax.set_title(f"T:{classes[y_val[i]]} P:{classes[preds[i]]}")
    ax.axis("off")
plt.tight_layout()
plt.show()
