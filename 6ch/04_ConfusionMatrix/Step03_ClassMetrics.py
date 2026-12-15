from sklearn.metrics import confusion_matrix, classification_report
labels = [0,0,0,1,1,1,2,2,2]
preds = [0,0,1,1,2,1,0,2,2]
print(confusion_matrix(labels, preds, labels=[0,1,2]))
print(classification_report(labels, preds, labels=[0,1,2], zero_division=0))
