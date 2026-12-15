import torch


arr = [1,2,3,4,]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tensor = torch.tensor(arr)
tensor = tensor.to(device)

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("torch cuda version:", torch.version.cuda)
print("gpu name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")

print("tensor device:", tensor.device)
