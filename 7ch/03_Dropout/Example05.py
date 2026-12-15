# 7강 3단원 | PPT 104–106 | 벡터 시각화
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path

torch.manual_seed(42)
torch.set_num_threads(min(4, torch.get_num_threads()))

x=torch.arange(1,21,dtype=torch.float32); d=nn.Dropout(.5); y=d(x)
plt.plot(x,label="Before"); plt.plot(y,label="After"); plt.legend(); plt.show()
