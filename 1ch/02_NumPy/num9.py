import numpy as np

labels = np.array([0, 0, 1, 0, 2, 2, 2, 1, 0])
# 예시: 0=Normal, 1=Scratch, 2=Ring
num_classes = int(labels.max()) + 1

one_hot = np.eye(num_classes, dtype=np.int32)[labels] #클래스 별로 단위벡터를 만들어준다

counts = np.bincount(labels, minlength=num_classes) # 클래스별 단위벡터에 갯수를 넣는다
total = counts.sum() #전체 갯수

# 간단한 역빈도 가중치(클래스 빈도 낮을수록 가중치 ↑)
weights = total / (counts + 1e-8) # 전체 갯수 / 클래스 별 갯수 (1e-8)이건 0으로 나누어지는거 방지용
                                  # 예를 들어 none 이 80개 center 이 3개면 83/80  83/3
                                  # 이런식으로 적게 나온 녀석에 가중치가 크게
weights = weights / weights.mean() # 평균 1로 스케일 위에서 계산된 값이 크지 않도록 노말라이즈

print("labels:", labels)
print("one_hot:\n", one_hot)
print("class counts:", counts)
print("class weights:", np.round(weights, 3))
