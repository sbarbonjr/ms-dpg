"""The frozen Table 5.3 synthetic generators."""

from __future__ import annotations

import numpy as np


def generate(name: str, seed: int, n: int = 1500, n_features: int = 50):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    if name == "G1":
        y0 = (X[:, 0] > 0) & (X[:, 1] > 0)
        y1 = (X[:, 0] > 0) & (X[:, 2] > 0)
    elif name == "G6":
        y0 = (X[:, 0] > 0) & (X[:, 1] > 0)
        y1 = (X[:, 0] > 0) & (X[:, 1] <= 0)
    elif name == "G2":
        X[:, 3] = 0.9 * X[:, 1] + np.sqrt(0.19) * rng.normal(size=n)
        y0, y1 = X[:, 1] > 0, X[:, 3] > 0
    elif name == "G3":
        y0, y1 = X[:, 4] > 0, X[:, 5] > 0
    elif name == "G4":
        y0 = X[:, 6] > 0
        y1 = y0 & (X[:, 7] > 0)
    elif name == "G5":
        y0, y1 = X[:, 8] > 0.5, X[:, 8] < -0.5
    else:
        raise ValueError(f"unknown generator: {name}")
    Y = np.column_stack((y0, y1, X[:, 10] > 0, X[:, 11] > 0.3)).astype(int)
    Y ^= (rng.random(Y.shape) < 0.05)
    if name == "G4":
        Y[:, 1] &= Y[:, 0]
    return X, Y
