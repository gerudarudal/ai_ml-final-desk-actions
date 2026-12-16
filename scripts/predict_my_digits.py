"""
[Assignment 2 - Optional] Classify my own handwritten digits with the trained My MLP.

Photo (black pen on white paper) -> MNIST-style 28x28 input:
  1. grayscale, keep only dark ink (paper texture / show-through removed)
  2. invert (MNIST = white digit on black background)
  3. crop to the digit, thicken the thin pen stroke
  4. resize so the longer side is 20 px, paste into 28x28, center by center of mass

Usage (from the final_project folder, after running scripts/my_mnist.py):
    python scripts/predict_my_digits.py <folder with images named like 7.jpg>
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from my_mnist_models import build_my_mlp, to_mnist  # noqa: E402

IMG_DIR = sys.argv[1] if len(sys.argv) > 1 else "my_digits"
WEIGHTS = "output/mnist_results/my_mlp.pt"
OUT_DIR = "output/mnist_results"


model = build_my_mlp()
model.load_state_dict(torch.load(WEIGHTS))
model.eval()

files = sorted(f for f in os.listdir(IMG_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))
inputs, labels = [], []
for f in files:
    inputs.append(to_mnist(os.path.join(IMG_DIR, f)))
    labels.append(os.path.splitext(f)[0])

with torch.no_grad():
    probs = model(torch.tensor(np.stack(inputs)))
pred = probs.argmax(1)

correct = 0
fig, axes = plt.subplots(2, len(files), figsize=(2.2 * len(files), 4.4))
axes = np.array(axes).reshape(2, -1)
for i, f in enumerate(files):
    p, conf = pred[i].item(), probs[i, pred[i]].item() * 100
    ok = str(p) == labels[i]
    correct += ok
    print(f"{f}: label {labels[i]} -> predicted {p} ({conf:.1f}%)  {'O' if ok else 'X'}")
    photo = ImageOps.exif_transpose(Image.open(os.path.join(IMG_DIR, f))).convert("L")
    axes[0, i].imshow(photo, cmap="gray"); axes[0, i].axis("off")
    axes[0, i].set_title(f"photo ({labels[i]})")
    axes[1, i].imshow(inputs[i], cmap="gray"); axes[1, i].axis("off")
    axes[1, i].set_title(f"pred {p} ({conf:.0f}%)", color="green" if ok else "red")
print(f"Accuracy on my digits: {correct}/{len(files)}")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "my_digits_prediction.png"), dpi=150)
np.save(os.path.join(OUT_DIR, "my_digits_inputs.npy"), np.stack(inputs))
np.save(os.path.join(OUT_DIR, "my_digits_probs.npy"), probs.numpy())
