import torch
outputs = torch.tensor([[2.3,-1.2,0.7,4.1,0.5],[1.1,3.2,0.3,0.9,2.1],[0.5,0.8,4.5,1.2,0.3]])
labels = torch.tensor([3, 0, 2])
preds = torch.argmax(outputs, dim=1)
print("Predictions:", preds)
print("Correct:", (preds == labels).sum().item())
print("Accuracy:", (preds == labels).float().mean().item())
