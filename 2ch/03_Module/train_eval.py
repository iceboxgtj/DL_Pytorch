import torch
import torch.nn as nn
model = nn.Dropout(0.5)
x = torch.ones(10)
model.train()
print('train:', model(x))
model.eval()
with torch.no_grad():
    print('eval:', model(x))
