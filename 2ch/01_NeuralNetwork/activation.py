import torch
import torch.nn as nn
x = torch.tensor([-2., -1., 0., 1., 2.])
print('ReLU:', nn.ReLU()(x))
print('Sigmoid:', nn.Sigmoid()(x))
