import torch
from torch import nn
model = nn.Linear(4, 3)
x = torch.randn(2, 4)
if torch.cuda.is_available():
    try:
        model(x.to("cuda"))
    except RuntimeError as e:
        print("의도적 device 오류:", e)
else:
    print("CUDA 없음: GPU 오류 재현 생략")
device = torch.device("cpu")
model = model.to(device)
x = x.float().to(device)
labels = torch.tensor([0, 1], dtype=torch.long).to(device)
print(nn.CrossEntropyLoss()(model(x), labels).item())
