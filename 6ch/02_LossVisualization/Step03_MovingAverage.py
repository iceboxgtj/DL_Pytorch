import matplotlib.pyplot as plt

def moving_average(values, window=3):
    smoothed = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        part = values[start:i+1]
        smoothed.append(sum(part) / len(part))
    return smoothed

# 설명용 예시 값 (실제 학습 결과가 아님)
losses = [1.8, 1.3, 1.5, 0.9, 1.1, 0.7, 0.8, 0.5]
plt.plot(losses, label="Raw")
plt.plot(moving_average(losses), label="Moving average")
plt.legend()
plt.show()
