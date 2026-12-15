import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import os
import time

torch.manual_seed(42)
torch.set_num_threads(min(4, torch.get_num_threads()))
# 교재와 동일한 26x26 더미 데이터. 랜덤 라벨이므로 일반화 성능 실험에는 부적합.
X = torch.randn(500, 1, 26, 26)
y = torch.randint(0, 5, (500,))
train_dataset = TensorDataset(X[:400], y[:400])
val_dataset = TensorDataset(X[400:], y[400:])
class SimpleCNN(nn.Module):
    def __init__(self, channels=8):
        super().__init__()
        self.conv = nn.Conv2d(1, channels, 3)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(channels * 12 * 12, 5)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv(x)))
        x = x.view(x.size(0), -1)
        return self.fc(x)
def train_model(lr=0.001, opt_type="Adam", batch_size=32, epochs=10, channels=8, patience=None):
    torch.manual_seed(42)
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(42))
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    model = SimpleCNN(channels)
    criterion = nn.CrossEntropyLoss()
    if opt_type == "SGD":
        optimizer = optim.SGD(model.parameters(), lr=lr)
    else:
        optimizer = optim.Adam(model.parameters(), lr=lr)
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    best_loss = float("inf")
    best_state = None
    counter = 0
    start = time.perf_counter()
    for epoch in range(int(os.environ.get("DL_EPOCHS", str(epochs)))):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for inputs, labels in loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
        train_losses.append(running_loss / total)
        train_accs.append(correct / total)
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                running_loss += loss.item() * labels.size(0)
                correct += (outputs.argmax(dim=1) == labels).sum().item()
                total += labels.size(0)
        val_losses.append(running_loss / total)
        val_accs.append(correct / total)
        print(f"Epoch {epoch + 1}: Train {train_losses[-1]:.4f}, Val {val_losses[-1]:.4f}, Val Acc {val_accs[-1]:.4f}")
        if patience is not None:
            if val_losses[-1] < best_loss:
                best_loss = val_losses[-1]
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                counter = 0
            else:
                counter += 1
                if counter >= patience:
                    print("Early stopping!")
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    elapsed = time.perf_counter() - start
    params = sum(p.numel() for p in model.parameters())
    return model, train_losses, val_losses, train_accs, val_accs, params, elapsed

model, _, _, _, _, _, _ = train_model(epochs=5)
val_loader = DataLoader(val_dataset, batch_size=32)
model.eval()
mis_images = []
mis_preds = []
mis_labels = []
with torch.no_grad():
    for inputs, labels in val_loader:
        preds = model(inputs).argmax(dim=1)
        for i in range(len(labels)):
            if preds[i] != labels[i]:
                mis_images.append(inputs[i].cpu())
                mis_preds.append(preds[i].item())
                mis_labels.append(labels[i].item())
print("Misclassified:", len(mis_images))
if not mis_images:
    print("No misclassified samples")
else:
    fig, axes = plt.subplots(3, 3, figsize=(8, 8))
    for ax in axes.flat:
        ax.axis("off")
    for i in range(min(9, len(mis_images))):
        ax = axes.flat[i]
        ax.imshow(mis_images[i].squeeze().numpy(), cmap="gray")
        ax.set_title(f"T:{mis_labels[i]} P:{mis_preds[i]}")
    plt.tight_layout()
    plt.show()
