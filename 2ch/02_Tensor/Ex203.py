import torch
# Tensor 생성 (기울기 추적 활성화)
x = torch.tensor([2.0], requires_grad=True)

# 연산 수행
y = x ** 2  # y = x²

# 역전파 실행
y.backward()

# 기울기 출력
print(x.grad)  # 결과: tensor([4.])
