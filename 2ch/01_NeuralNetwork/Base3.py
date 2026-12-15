import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(0)


# 간단한 2차원 데이터 생성
N = 2000

X_train = torch.randn(N, 2)  # 2차원 점 생성

# x1 + x2 > 0 이면 1, 아니면 0
y_train = (X_train[:, 0] + X_train[:, 1] > 0).long() 
# 텐서라서 벡터 연산이 가능하기 때문에 저렇게 씀 
# 결과가 bool이기 때믄에 정수형으로 변환
'''
                                                                        y_list = []

                                                                        for i in range(len(X_train)):
                                                                            x1 = X_train[i][0]
                                                                            x2 = X_train[i][1]

                                                                            if x1 + x2 > 0:
                                                                                y_list.append(1)
                                                                            else:
                                                                                y_list.append(0)

                                                                        y_train = torch.tensor(y_list, dtype=torch.long)
'''
#저렇게 안하는 이유는 벡터연산을 걸어야 GPU를 써먹을 수 있다.

# 간단한 선형 모델 정의
model = nn.Linear(2, 2) # 입력 2차원, 출력 2클래스

# 손실 함수와 최적화 도구
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 학습 루프
for epoch in range(5000):
    optimizer.zero_grad()
    outputs = model(X_train) #원시 예측 점수
    loss = criterion(outputs, y_train) #원시 예측 점수와 정답 라벨을 이용해 평균 오차 계산
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(f'Epoch [{epoch+1}/5000], Loss: {loss.item():.4f} ')
