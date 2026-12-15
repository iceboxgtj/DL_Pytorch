import numpy as np

wafer = np.array([
    [0, 0, 1, 1, 0],
    [0, 2, 2, 1, 0],
    [1, 2, 2, 1, 1],
    [0, 1, 1, 0, 0],
    [0, 0, 1, 0, 0],
])

defect_mask = wafer > 1 # 결함(2 이상)만 True
#defect_mask = wafer >= 2 # 결함(2 이상)만 True
defect_pixels = np.sum(defect_mask)
total_pixels = wafer.size
defect_ratio = defect_pixels / total_pixels

print("wafer:\n", wafer)
print("\ndefect_mask:\n", defect_mask.astype(int)) # 이렇게 하면 숫자로 출력
print("\ndefect_mask:\n", defect_mask) #이렇게 하면 True False로 출력
print("\n결함 픽셀 수:", defect_pixels)
print("전체 픽셀 수:", total_pixels)
print("결함 비율:", defect_ratio)
