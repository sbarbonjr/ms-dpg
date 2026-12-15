"""Registered real-data loading and 60/20/20 splitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import fetch_openml
from skmultilearn.model_selection import iterative_train_test_split


@dataclass
class RealDataset:
    name: str
    X: np.ndarray
    Y: np.ndarray
    feature_names: list[str]
    metadata: dict


def load_openml(name: str, all_labels: bool = False) -> RealDataset:
    # Name-only OpenML lookup selects legacy single-target versions for scene and
    # yeast. These pinned active versions are the documented multi-label records.
    versions = {"emotions": 3, "scene": 4, "yeast": 4}
    data = fetch_openml(name=name, version=versions.get(name), as_frame=True, parser="auto")
    frame = data.frame
    target_names = list(data.target_names or [])
    if not target_names:
        raise RuntimeError(f"{name}: OpenML supplied no target names")
    X_frame = frame.drop(columns=target_names).select_dtypes(include=["number"]).copy()
    X_frame = X_frame.fillna(X_frame.median(numeric_only=True))
    labels = frame[target_names].astype("category").apply(lambda x: x.cat.codes)
    Y = (labels.to_numpy() > 0).astype(int)
    if name == "yeast" and not all_labels:
        # Registered protocol: the 8 most frequent of 14 labels (pilot max_labels cap).
        keep = np.argsort(Y.mean(axis=0))[-8:]
        Y = Y[:, keep]
        target_names = [target_names[i] for i in keep]
    details = data.details
    return RealDataset(name, X_frame.to_numpy(float), Y, list(X_frame.columns),
                       {"source": "OpenML", "data_id": details.get("id"),
                        "version": details.get("version"), "targets": target_names})


def split_60_20_20(X: np.ndarray, Y: np.ndarray, seed: int):
    # The iterative splitter accepts a sparse/dense Y matrix; first retain 60% train.
    # It draws from the global numpy RNG and exposes no random_state, so seed it here.
    np.random.seed(seed)
    index = np.random.default_rng(seed).permutation(len(X))
    X, Y = X[index], Y[index]
    X_train, Y_train, X_remaining, Y_remaining = iterative_train_test_split(X, Y, test_size=.4)
    X_val, Y_val, X_test, Y_test = iterative_train_test_split(X_remaining, Y_remaining, test_size=.5)
    return X_train, Y_train, X_val, Y_val, X_test, Y_test


def random_split_60_20_20(X: np.ndarray, Y: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    index = rng.permutation(len(X))
    n_train, n_val = int(.6 * len(X)), int(.2 * len(X))
    return (X[index[:n_train]], Y[index[:n_train]], X[index[n_train:n_train+n_val]],
            Y[index[n_train:n_train+n_val]], X[index[n_train+n_val:]], Y[index[n_train+n_val:]])
