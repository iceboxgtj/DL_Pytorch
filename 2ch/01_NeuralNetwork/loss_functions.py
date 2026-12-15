import torch
import torch.nn as nn
print('MSE:', nn.MSELoss()(torch.tensor([2., 4.]), torch.tensor([1., 3.])))
print('BCE:', nn.BCELoss()(torch.tensor([0.2, 0.8]), torch.tensor([0., 1.])))
logits = torch.tensor([[2., 1., 0.], [0., 1., 2.]])
print('CrossEntropy:', nn.CrossEntropyLoss()(logits, torch.tensor([0, 2])))
