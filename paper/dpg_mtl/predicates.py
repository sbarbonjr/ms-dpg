"""Directional predicate keys and pre-registered matching modes."""

from __future__ import annotations

import numpy as np

Predicate = tuple[int, float | int, str]


def quantile_edges(X: np.ndarray, bins: int) -> list[np.ndarray]:
    if bins not in (16, 32):
        raise ValueError("quantile matching supports 16 or 32 bins")
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    return [np.quantile(X[:, j], quantiles) for j in range(X.shape[1])]


def predicate_key(feature: int, threshold: float, direction: str, mode: str,
                  edges: list[np.ndarray] | None = None) -> Predicate:
    if direction not in ("<=", ">"):
        raise ValueError("direction must be '<=' or '>'")
    if mode == "round6":
        return (int(feature), round(float(threshold), 6), direction)
    if mode not in ("q16", "q32") or edges is None:
        raise ValueError("quantile modes require training quantile edges")
    return (int(feature), int(np.searchsorted(edges[feature], threshold)), direction)
