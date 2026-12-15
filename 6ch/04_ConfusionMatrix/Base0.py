from sklearn.metrics import confusion_matrix

# 실제 레이블과 예측 레이블
y_true = [0, 1, 2, 0, 1, 2, 0, 1, 2]
y_pred = [0, 2, 1, 0, 1, 2, 0, 2, 2]

# Confusion Matrix 생성
cm = confusion_matrix(y_true, y_pred)

print("Confusion Matrix:")
print(cm)
