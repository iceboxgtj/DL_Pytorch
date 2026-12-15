from sklearn.metrics import accuracy_score, balanced_accuracy_score
labels = [0] * 90 + [1] * 10
preds = [0] * 100
print("Accuracy:", accuracy_score(labels, preds))
print("Balanced accuracy:", balanced_accuracy_score(labels, preds))
