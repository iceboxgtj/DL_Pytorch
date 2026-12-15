import numpy as np

# 5x5 빈 이미지 생성
image = np.zeros((5, 5))

# 중앙 십자가 패턴 그리기
image[2, :] = 1  # 가로줄(행) 2를 3또는 1로 바꾸면서 가로인지 확인
image[:, 2] = 1  # 세로줄(열) 2를 3또는 1로 바꾸면서 세로인지 확인

print("십자가 패턴:")
print(image)
print("\n총 픽셀 수:", image.size)
print("활성 픽셀 수:", np.sum(image))
