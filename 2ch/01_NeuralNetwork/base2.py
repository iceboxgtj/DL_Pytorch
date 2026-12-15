import torch

# 자동 미분 활성화
x = torch.tensor([1.0], requires_grad=True)
y = torch.tensor([2.0], requires_grad=True)

# 연산 수행
z = x * y + y ** 2

# 역전파 수행
z.backward() #z가 줄어들어 들려면 x랑 y를 어떻게 바꿔야 하는지 계산해줘

# 기울기 확인
print(x.grad) # dz/dx
print(y.grad) # dz/dy
