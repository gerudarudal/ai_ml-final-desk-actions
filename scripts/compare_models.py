"""
[Assignment 2] Compare the trained Baseline MLP and My MLP (no re-training).

Needs the weights saved by scripts/my_mnist.py:
    output/mnist_results/baseline_mlp.pt
    output/mnist_results/my_mlp.pt

Run from the repository root (the folder that contains README.md):
    python scripts/compare_models.py                 # MNIST test set only
    python scripts/compare_models.py <digits folder> # + my handwritten digits (files named like 7.jpg)
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from my_mnist_models import build_baseline, build_my_mlp, to_mnist  # noqa: E402

RES = "output/mnist_results"
DIGITS_DIR = sys.argv[1] if len(sys.argv) > 1 else None


def load(build, name):
    model = build()
    model.load_state_dict(torch.load(os.path.join(RES, name)))
    model.eval()  # Dropout off, BatchNorm uses running statistics
    return model


models = {
    "Baseline MLP": load(build_baseline, "baseline_mlp.pt"),
    "My MLP": load(build_my_mlp, "my_mlp.pt"),
}

# -------------------------
# 1. MNIST test set (10,000 images)
# -------------------------
test = datasets.MNIST(root="./data", train=False, download=True)
X = test.data.float() / 255.0
y = test.targets

preds = {}
with torch.no_grad():
    for name, m in models.items():
        preds[name] = m(X).argmax(1)

print("===== MNIST test set (10,000 images) =====")
print(f"{'Model':<14}{'Params':>10}{'Accuracy':>10}{'Errors':>8}")
for name, m in models.items():
    wrong = (preds[name] != y).sum().item()
    params = sum(p.numel() for p in m.parameters())
    print(f"{name:<14}{params:>10,}{100 * (1 - wrong / len(y)):>9.2f}%{wrong:>8}")

print("\n===== Errors per digit =====")
print(f"{'digit':<10}" + "".join(f"{d:>6}" for d in range(10)))
for name in models:
    per = [((preds[name] != y) & (y == d)).sum().item() for d in range(10)]
    print(f"{name.split()[0]:<10}" + "".join(f"{e:>6}" for e in per))

b, m = preds["Baseline MLP"] != y, preds["My MLP"] != y
print("\n===== Who fixed what =====")
print(f"Wrong in both models      : {(b & m).sum().item()}")
print(f"Baseline wrong -> My right: {(b & ~m).sum().item()}  (fixed by My MLP)")
print(f"Baseline right -> My wrong: {(~b & m).sum().item()}  (newly broken)")

# -------------------------
# 2. My handwritten digits (optional)
# -------------------------
if DIGITS_DIR:
    files = sorted(f for f in os.listdir(DIGITS_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    inputs = torch.tensor(np.stack([to_mnist(os.path.join(DIGITS_DIR, f)) for f in files]))
    labels = [os.path.splitext(f)[0] for f in files]

    print("\n===== My handwritten digits =====")
    print(f"{'file':<10}{'label':>6}" + "".join(f"{n:>22}" for n in models))
    probs = {}
    with torch.no_grad():
        for name, mdl in models.items():
            probs[name] = mdl(inputs)
    score = {n: 0 for n in models}
    for i, f in enumerate(files):
        row = f"{f:<10}{labels[i]:>6}"
        for name in models:
            p = probs[name][i].argmax().item()
            conf = probs[name][i, p].item() * 100
            ok = str(p) == labels[i]
            score[name] += ok
            row += f"{f'{p} ({conf:5.1f}%) ' + ('O' if ok else 'X'):>22}"
        print(row)
    print("accuracy  " + " " * 6 + "".join(f"{f'{score[n]}/{len(files)}':>22}" for n in models))

    # figure: input image + both predictions
    fig, axes = plt.subplots(1, len(files), figsize=(2.4 * len(files), 3))
    for i, ax in enumerate(np.atleast_1d(axes)):
        ax.imshow(inputs[i], cmap="gray")
        ax.axis("off")
        lines = [f"label {labels[i]}"]
        for name in models:
            p = probs[name][i].argmax().item()
            lines.append(f"{name.split()[0]}: {p} ({probs[name][i, p].item() * 100:.0f}%)")
        ax.set_title("\n".join(lines), fontsize=10)
    plt.tight_layout()
    out = os.path.join(RES, "compare_my_digits.png")
    plt.savefig(out, dpi=150)
    print(f"\nSaved: {out}")
