"""Loader for the extended benchmarks (see PROTOCOL.md).

Kept separate from dpg_mtl.data so that the registered loader stays unchanged. The
differences are that binary categorical features are encoded, constant features are
dropped, and the label subset is selected by an explicit mode.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sklearn.datasets import fetch_openml

VERSIONS = {
    "image": 2, "birds": 3, "slashdot": 3, "langlog": 1, "enron": 2, "genbase": 2,
    # Existing benchmarks, used only for the replication check.
    "emotions": 3, "scene": 4, "yeast": 4,
}
NEW_DATASETS = ("image", "birds", "slashdot", "langlog", "enron", "genbase")
LABEL_MODES = ("top8", "min20")


@dataclass
class Benchmark:
    name: str
    labels: str
    X: np.ndarray
    Y: np.ndarray
    feature_names: list[str]
    label_names: list[str]


def select_labels(Y: np.ndarray, mode: str) -> np.ndarray:
    """Column indices kept by a label mode."""
    if mode == "top8":
        # Same expression as the registered yeast protocol; all labels if at most 8.
        return np.arange(Y.shape[1]) if Y.shape[1] <= 8 else np.argsort(Y.mean(axis=0))[-8:]
    if mode == "min20":
        return np.flatnonzero(Y.sum(axis=0) >= 20)
    raise ValueError(f"unknown label mode {mode}")


@lru_cache(maxsize=4)
def load_benchmark(name: str, labels: str = "top8") -> Benchmark:
    data = fetch_openml(name=name, version=VERSIONS[name], as_frame=True, parser="auto")
    frame = data.frame
    targets = list(data.target_names or [])
    if not targets:
        raise RuntimeError(f"{name}: OpenML supplied no target names")
    features = frame.drop(columns=targets)

    columns = {}
    for column in features.columns:
        series = features[column]
        if series.dtype.kind in "biuf":
            columns[column] = series.astype(float).fillna(series.astype(float).median()).to_numpy()
        elif series.nunique() == 2:
            columns[column] = series.astype("category").cat.codes.astype(float).to_numpy()
    kept = [c for c, v in columns.items() if np.ptp(v) > 0]
    X = np.column_stack([columns[c] for c in kept])

    Y = (frame[targets].astype("category").apply(lambda c: c.cat.codes).to_numpy() > 0).astype(int)
    keep = select_labels(Y, labels)
    return Benchmark(name, labels, X, Y[:, keep], kept, [targets[i] for i in keep])
