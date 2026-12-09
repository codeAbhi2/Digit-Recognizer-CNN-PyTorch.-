"""
Project A (Computer Vision): Handwritten Digit Recognizer with a CNN (PyTorch)

A Convolutional Neural Network learns to read handwritten digits 0-9.
By default it uses the small digits dataset that comes with scikit-learn, so it
runs with NO download. For the famous MNIST dataset, run with:  --mnist

Run:
    pip install torch scikit-learn matplotlib
    python cv_digit_recognizer_cnn.py              # quick, built-in dataset
    pip install torchvision
    python cv_digit_recognizer_cnn.py --mnist      # bigger, standard dataset

Outputs: training_curve.png, predictions.png, digit_cnn.pt
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

parser = argparse.ArgumentParser()
parser.add_argument("--mnist", action="store_true", help="use MNIST (needs torchvision + internet)")
parser.add_argument("--epochs", type=int, default=30)
args = parser.parse_args()

torch.manual_seed(42)
np.random.seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- 1. Load data ----------
def load_data():
    if args.mnist:
        from torchvision import datasets

        train = datasets.MNIST("data", train=True, download=True)
        test = datasets.MNIST("data", train=False, download=True)
        X_train = train.data.float().unsqueeze(1) / 255.0
        X_test = test.data.float().unsqueeze(1) / 255.0
        return X_train, train.targets, X_test, test.targets
    digits = load_digits()
    X = torch.tensor(digits.images / 16.0, dtype=torch.float32).unsqueeze(1)  # (N,1,8,8)
    y = torch.tensor(digits.target, dtype=torch.long)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, y_train, X_test, y_test


X_train, y_train, X_test, y_test = load_data()
print(f"Train images: {len(X_train)} | Test images: {len(X_test)} | Image shape: {tuple(X_train.shape[1:])}")


# ---------- 2. Define the CNN ----------
class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.LazyLinear(64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = DigitCNN().to(device)
model(X_train[:2].to(device))  # lets LazyLinear figure out its input size
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)


def accuracy(X, y):
    model.eval()
    with torch.no_grad():
        preds = model(X.to(device)).argmax(1).cpu()
    return (preds == y).float().mean().item(), preds


# ---------- 3. Train ----------
history = {"loss": [], "test_acc": []}
for epoch in range(1, args.epochs + 1):
    model.train()
    total = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(xb)
    acc, _ = accuracy(X_test, y_test)
    history["loss"].append(total / len(X_train))
    history["test_acc"].append(acc)
    print(f"Epoch {epoch:2d}/{args.epochs} | loss {history['loss'][-1]:.4f} | test accuracy {acc:.3f}")

# ---------- 4. Evaluate and save ----------
final_acc, preds = accuracy(X_test, y_test)
print(f"\nFinal test accuracy: {final_acc:.3%}")
torch.save(model.state_dict(), "digit_cnn.pt")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(history["loss"]); ax[0].set_title("Training loss"); ax[0].set_xlabel("epoch")
ax[1].plot(history["test_acc"]); ax[1].set_title("Test accuracy"); ax[1].set_xlabel("epoch")
plt.savefig("training_curve.png", dpi=150, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(2, 6, figsize=(10, 4))
for ax, img, true, pred in zip(axes.ravel(), X_test, y_test, preds):
    ax.imshow(img.squeeze(), cmap="gray_r")
    ax.set_title(f"pred {pred.item()}", color="green" if pred == true else "red")
    ax.axis("off")
plt.suptitle("Model predictions (green = correct)")
plt.savefig("predictions.png", dpi=150, bbox_inches="tight")
print("Saved: training_curve.png, predictions.png, digit_cnn.pt")
