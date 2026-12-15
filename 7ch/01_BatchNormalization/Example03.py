# 7강 1단원 | PPT 16–19 | Conv와 BN 수치 비교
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

X_train, y_train, X_val, y_val, classes = load_data()
images = X_train[:16]
conv = nn.Conv2d(1,16,3,padding=1)
bn = nn.BatchNorm2d(16)
conv_out = conv(images[:1]); bn_out = bn(conv_out)
for name, value in [('Conv', conv_out), ('BN', bn_out)]:
    print(name, value.shape, value.mean().item(), value.std().item())
fig, axes = plt.subplots(1, 3)
for ax, im, title in zip(axes, [images[0,0], conv_out[0,0], bn_out[0,0]], ['Wafer','Conv','BN']):
    ax.imshow(im.detach(), cmap='viridis'); ax.set_title(title)
plt.show()
