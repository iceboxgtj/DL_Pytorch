import numpy as np

# 클래스 1 샘플들
class1 = np.array([1, 2, 3])

# 클래스 2 샘플들
class2 = np.array([4, 5, 6])

mean1 = np.mean(class1)
mean2 = np.mean(class2)
std1 = np.std(class1)
std2 = np.std(class2)

print("클래스 1 - 평균:", mean1, "표준편차:", std1)
print("클래스 2 - 평균:", mean2, "표준편차:", std2)
print("평균 차이:", abs(mean2 - mean1))
