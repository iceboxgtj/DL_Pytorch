import numpy as np
import torch

# 버전확인
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("torch cuda version:", torch.version.cuda)
print("gpu name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")

# numpy 배열 생성
arr = np.array([[1, 2], [3, 4]])
print("numpy 배열:", arr)
print("타입:", type(arr))


# torch Tensor로 변환
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tensor = torch.tensor(arr)
tensor = tensor.to(device)

print("torch Tensor:", tensor)
print("타입:", type(tensor))

# 속성 확인
print("dtype:", tensor.dtype)  # 데이터 타입
print("shape:", tensor.shape)  # 형태
print("device:", tensor.device)  # 연산 장치
