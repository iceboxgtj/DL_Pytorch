# 7강 3단원 | PPT 100–103 | eval 모드
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path

torch.manual_seed(42)
torch.set_num_threads(min(4, torch.get_num_threads()))

d=nn.Dropout(.5); d.eval(); x=torch.ones(1,20)
assert torch.equal(d(x),x); print(d(x)); print(d(x))
