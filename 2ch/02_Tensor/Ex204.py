import torch


x = torch.rand((28, 28))
print(f"3:------------\n {x}")
x = x.view(1, 1, 28, 28)
print(f"4:------------\n {x}")

x = torch.rand((3, 4, 5))
print(f"1:------------\n {x}")
x_flat = x.view(-1)  # 60
print(f"2:------------\n {x_flat}")




x = torch.rand((2, 3, 4))
print(f"5:------------\n {x}")
x = x.view(4, 6)
print(f"6:------------\n {x}")
