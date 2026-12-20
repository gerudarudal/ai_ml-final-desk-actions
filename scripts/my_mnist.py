"""
[Assignment 2] MNIST Classification - My MLP vs Baseline MLP

Baseline : 784 -> Linear 512 -> Tanh -> Linear 10 -> Softmax
My MLP   : 784 -> [Linear 512 -> BN -> ReLU -> Dropout]
                -> [Linear 256 -> BN -> ReLU -> Dropout]
                -> Linear 10 -> Softmax

Fair comparison: same data, Adam(lr=1e-3), batch 64, 10 epochs,
same Softmax + hand-written cross-entropy, same random seed.

Run from the repository root (the folder that contains README.md):
    python scripts/my_mnist.py
Outputs are saved to output/mnist_results/.
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from my_mnist_models import build_baseline, build_my_mlp  # noqa: E402  (model definitions)

EPOCHS = 10
BATCH_SIZE = 64
LR = 1e-3
SEED = 0
OUT_DIR = "output/mnist_results"
os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------
# Data (same as ex2_mnist.py)
# -------------------------
transform = transforms.ToTensor()
train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

X_train = train_dataset.data.float() / 255.0
X_test = test_dataset.data.float() / 255.0
y_train = F.one_hot(train_dataset.targets, num_classes=10).float()
y_test = F.one_hot(test_dataset.targets, num_classes=10).float()

train_data = TensorDataset(X_train, y_train)
test_data = TensorDataset(X_test, y_test)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)


def cross_entropy(outputs, labels):
    # Cross-Entropy between probabilities and one-hot labels (same as baseline)
    return -torch.sum(labels * torch.log(outputs.clamp_min(1e-8)), dim=1).mean()


# -------------------------
# Train + Validate
# -------------------------
def train_and_evaluate(name, model):
    torch.manual_seed(SEED)  # same batch order for both models
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    print(f"\n===== {name} =====")
    for epoch in range(EPOCHS):
        model.train()  # IMPORTANT: turn Dropout/BatchNorm back to training mode
        total_loss = 0.0
        for images, labels in train_loader:
            outputs = model(images)
            loss = cross_entropy(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        train_loss = total_loss / len(train_loader)

        model.eval()  # Dropout off, BatchNorm uses running statistics
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                outputs = model(images)
                val_loss += cross_entropy(outputs, labels).item()
                predicted = torch.argmax(outputs, dim=1)
                ground_truth = torch.argmax(labels, dim=1)
                correct += (predicted == ground_truth).sum().item()
                total += labels.size(0)
        val_loss /= len(test_loader)
        val_acc = 100 * correct / total

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_acc:.2f}%"
        )

    history["wrong"] = total - correct
    history["params"] = sum(p.numel() for p in model.parameters())
    return history


torch.manual_seed(SEED)
baseline = build_baseline()
torch.manual_seed(SEED)
my_mlp = build_my_mlp()

results = {
    "Baseline MLP": train_and_evaluate("Baseline MLP", baseline),
    "My MLP": train_and_evaluate("My MLP", my_mlp),
}

# -------------------------
# Summary
# -------------------------
print("\n===== Summary (epoch 10) =====")
print(f"{'Model':<14}{'Params':>10}{'TrainLoss':>11}{'ValLoss':>9}{'Gap(x)':>8}{'ValAcc':>9}{'Wrong':>7}")
for name, h in results.items():
    gap = h["val_loss"][-1] / h["train_loss"][-1]
    print(
        f"{name:<14}{h['params']:>10,}{h['train_loss'][-1]:>11.4f}"
        f"{h['val_loss'][-1]:>9.4f}{gap:>8.1f}{h['val_acc'][-1]:>8.2f}%{h['wrong']:>7}"
    )

with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
    json.dump(results, f, indent=2)

# -------------------------
# Figures for the report
# -------------------------
epochs = range(1, EPOCHS + 1)
colors = {"Baseline MLP": "tab:gray", "My MLP": "tab:blue"}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name, h in results.items():
    axes[0].plot(epochs, h["train_loss"], "--", color=colors[name], label=f"{name} (train)")
    axes[0].plot(epochs, h["val_loss"], "-", color=colors[name], label=f"{name} (val)")
    axes[1].plot(epochs, h["val_acc"], "-o", color=colors[name], label=name)
axes[0].set_title("Loss")
axes[0].set_xlabel("Epoch")
axes[0].legend()
axes[1].set_title("Validation Accuracy (%)")
axes[1].set_xlabel("Epoch")
axes[1].legend()
for ax in axes:
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "loss_acc_curves.png"), dpi=150)
print(f"\nSaved: {OUT_DIR}/loss_acc_curves.png, {OUT_DIR}/results.json")

# Torch model weights (used by compare_models.py and predict_my_digits.py)
torch.save(baseline.state_dict(), os.path.join(OUT_DIR, "baseline_mlp.pt"))
torch.save(my_mlp.state_dict(), os.path.join(OUT_DIR, "my_mlp.pt"))
