# PDF 168–170 (추가) | 4강 실제 데이터 연결 검증 (학습 없음)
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

from pathlib import Path
import pandas as pd
import numpy as np
import cv2
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

def normalize_label(value):
    while isinstance(value, (list, tuple, np.ndarray)):
        if np.size(value) == 0:
            return None
        value = value[0]
    return value if isinstance(value, str) and value.strip() else None

if __name__ == "__main__":
    path = Path(__file__).resolve().parents[2] / "data" / "LSWMD.pkl"
    df = pd.read_pickle(path)  # 강사가 제공한 신뢰할 수 있는 파일만 사용
    df["label_name"] = df["failureType"].apply(normalize_label)
    df = df.dropna(subset=["label_name"])
    x = np.stack([cv2.resize(w, (28, 28), interpolation=cv2.INTER_NEAREST) for w in df["waferMap"]]).astype(np.float32) / 2.0
    x_train, x_test, y_train, y_test = train_test_split(x, df["label_name"].to_numpy(), test_size=0.2, random_state=42, stratify=df["label_name"])
    le = LabelEncoder().fit(y_train)
    dataset = TensorDataset(torch.from_numpy(x_train).unsqueeze(1), torch.tensor(le.transform(y_train), dtype=torch.long))
    images, labels = next(iter(DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)))
    model = WaferCNN(len(le.classes_))
    model.eval()
    with torch.no_grad():
        logits = model(images)
        loss = nn.CrossEntropyLoss()(logits, labels)
    print("Classes:", le.classes_)
    print(images.shape, logits.shape, "Loss:", loss.item())
