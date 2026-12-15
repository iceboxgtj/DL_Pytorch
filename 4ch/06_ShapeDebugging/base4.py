from pathlib import Path
from torch.utils.data import Dataset, DataLoader

import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt
import traceback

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

# train / test 분리
X_train, X_test, y_train_raw, y_test_raw = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# 같은 라벨 매핑 적용
y_train = le.transform(y_train_raw)
y_test = le.transform(y_test_raw)

# numpy -> tensor 변환
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

# CNN 입력 형태로 채널 차원 추가
X_train_tensor = X_train_tensor.unsqueeze(1)
X_test_tensor = X_test_tensor.unsqueeze(1)

# 라벨 tensor 변환
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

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

def verify_model_shapes(model, input_shape=(1, 1, 28, 28)):
    
    print("=" * 50)
    print("모델 Shape 검증 시작")
    print("=" * 50)

    x = torch.randn(*input_shape)
    print(f"\n입력 shape: {x.shape}")

    hooks = []
    layer_outputs = []

    def _shape_str(obj):
        if torch.is_tensor(obj):
            return str(tuple(obj.shape))
        if isinstance(obj, (list, tuple)):
            parts = []
            for v in obj:
                parts.append(_shape_str(v))
            return "[" + ", ".join(parts) + "]"
        return str(type(obj))

    def _hook_fn(name):
        def fn(module, inp, out):
            layer_outputs.append((name, module.__class__.__name__, _shape_str(out)))
        return fn

    for name, module in model.named_modules():
        if name == "":
            continue
        if len(list(module.children())) == 0:
            hooks.append(module.register_forward_hook(_hook_fn(name)))

    model.eval()

    try:
        with torch.no_grad():
            output = model(x)

        print(f"\n***출력 shape: {_shape_str(output)}")

        print("\n" + "=" * 20 + " 레이어별 출력 " + "=" * 20)
        for n, cls, shp in layer_outputs:
            print(f"{n} ({cls}) -> {shp}")

        print("\n" + "=" * 50)
        print("모델 Shape 검증 완료.")
        print("=" * 50)

    except Exception as e:
        print("\n" + "=" * 50)
        print("모델 Shape 검증 중 오류 발생!")
        traceback.print_exc()
        print(f"오류: {e}")
        print("=" * 50)

    finally:
        for hook in hooks:
            hook.remove()

        print("\n" + "=" * 50)
        print("모델 Shape 검증 종료")
        print("=" * 50)

class BadCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        self.conv2 = nn.Conv2d(32, 128, kernel_size=3)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.fc(x)
        return x

class GoodCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        self.conv2 = nn.Conv2d(32, 128, kernel_size=3)
        self.fc = nn.Linear(128 * 24 * 24, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

num_classes = len(le.classes_)

#bad_model = BadCNN(num_classes)
good_model = GoodCNN(num_classes)

#print("\nBadCNN 테스트")
#verify_model_shapes(bad_model, input_shape=(1, 1, 28, 28))

print("\nGoodCNN 테스트")
verify_model_shapes(good_model, input_shape=(1, 1, 28, 28))

print("\n실제 train_loader 배치로도 확인")
images, labels = next(iter(train_loader))
print("배치 입력 shape:", images.shape)

#try:
 #   out = bad_model(images)
#    print("BadCNN 출력 shape:", out.shape)
#except Exception as e:
#   print("BadCNN 실제 배치 테스트 에러:", e)

try:
    out = good_model(images)
    print("GoodCNN 출력 shape:", out.shape)
except Exception as e:
    print("GoodCNN 실제 배치 테스트 에러:", e)
