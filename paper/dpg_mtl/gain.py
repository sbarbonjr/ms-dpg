"""Per-label Gini gains with directional attribution."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.tree import _tree

from .predicates import Predicate, predicate_key


def positive_index(classes: np.ndarray) -> int | None:
    found = np.flatnonzero(np.asarray(classes) == 1)
    return int(found[0]) if found.size else None


def _gini(probabilities: np.ndarray) -> float:
    return float(1.0 - np.dot(probabilities, probabilities))


def directional_gains(estimator, label: int, classes: np.ndarray, mode: str,
                      edges=None) -> dict[Predicate, float]:
    """Aggregate a native estimator's labelled directional gains exactly as preregistered."""
    tree = estimator.tree_
    pos = positive_index(classes)
    output: defaultdict[Predicate, float] = defaultdict(float)
    if pos is None:
        return dict(output)
    for node, left in enumerate(tree.children_left):
        if left == _tree.TREE_LEAF:
            continue
        right = int(tree.children_right[node])
        left = int(left)
        weights = tree.weighted_n_node_samples
        gain = (weights[node] * _gini(tree.value[node, label, :])
                - weights[left] * _gini(tree.value[left, label, :])
                - weights[right] * _gini(tree.value[right, label, :]))
        if gain <= 0.0:
            continue
        q_left = float(tree.value[left, label, pos])
        q_right = float(tree.value[right, label, pos])
        feature, threshold = int(tree.feature[node]), float(tree.threshold[node])
        if q_left == q_right:
            output[predicate_key(feature, threshold, "<=", mode, edges)] += gain / 2.0
            output[predicate_key(feature, threshold, ">", mode, edges)] += gain / 2.0
        else:
            direction = "<=" if q_left > q_right else ">"
            output[predicate_key(feature, threshold, direction, mode, edges)] += gain
    return dict(output)
