"""
Shared definitions for Assignment 2 (imported by my_mnist.py, compare_models.py, predict_my_digits.py).

- build_baseline(): the course baseline MLP (ex2_mnist.py)
- build_my_mlp():   my improved MLP
- to_mnist(path):   photo of a handwritten digit -> MNIST-style 28x28 array in [0, 1]
"""
import numpy as np
import torch.nn as nn
from PIL import Image, ImageFilter, ImageOps


def build_baseline():
    # 784 -> Linear 512 -> Tanh -> Linear 10 -> Softmax
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 512),
        nn.Tanh(),
        nn.Linear(512, 10),
        nn.Softmax(dim=1),
    )


def build_my_mlp():
    # 784 -> [Linear 512 -> BN -> ReLU -> Dropout] -> [Linear 256 -> BN -> ReLU -> Dropout] -> Linear 10 -> Softmax
    return nn.Sequential(
        nn.Flatten(),
        # Block 1
        nn.Linear(28 * 28, 512),
        nn.BatchNorm1d(512),   # stabilize the distribution of each layer
        nn.ReLU(),             # gradient = 1 for x > 0 -> no vanishing gradient
        nn.Dropout(0.2),       # randomly turn off 20% of neurons -> less memorizing
        # Block 2
        nn.Linear(512, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Dropout(0.2),
        # Output
        nn.Linear(256, 10),
        nn.Softmax(dim=1),
    )


def to_mnist(path):
    """Photo (dark pen on light paper) -> 28x28 float array, white digit on black, like MNIST.

    1. grayscale, keep only dark ink (paper shadows / show-through removed)
    2. invert (MNIST = white digit on black background)
    3. crop to the digit, thicken the thin pen stroke
    4. resize so the longer side is 20 px, paste into 28x28, center by center of mass
    """
    img = ImageOps.exif_transpose(Image.open(path)).convert("L")
    img.thumbnail((1000, 1000))                       # speed up
    a = np.asarray(img).astype(np.float32)
    # compare each pixel with its local paper brightness, so shadows are not taken as ink
    background = np.asarray(img.filter(ImageFilter.MedianFilter(31))).astype(np.float32)
    ink = a < background - 60
    # remove isolated specks (erode then dilate) before finding the digit's bounding box
    m = Image.fromarray((ink * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    ink = np.asarray(m) > 0
    ys, xs = np.nonzero(ink)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    digit = Image.fromarray((ink[y0:y1, x0:x1] * 255).astype(np.uint8))
    # thicken the stroke so it survives down-scaling (MNIST strokes are ~2-3 px wide)
    stroke = max(3, int(max(digit.size) / 25) | 1)
    digit = digit.filter(ImageFilter.MaxFilter(stroke))
    # fit into 20x20 keeping the aspect ratio
    w, h = digit.size
    s = 20 / max(w, h)
    digit = digit.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(digit, ((28 - digit.size[0]) // 2, (28 - digit.size[1]) // 2))
    # shift so the center of mass is at the image center (same as MNIST)
    c = np.asarray(canvas).astype(np.float32)
    yy, xx = np.indices(c.shape)
    cy, cx = (yy * c).sum() / c.sum(), (xx * c).sum() / c.sum()
    canvas = canvas.transform((28, 28), Image.AFFINE, (1, 0, cx - 14, 0, 1, cy - 14))
    return np.asarray(canvas).astype(np.float32) / 255.0
