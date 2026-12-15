"""Fractional sink masses and path records for native multi-output forests."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from sklearn.tree import _tree

from .gain import directional_gains, positive_index
from .predicates import Predicate, predicate_key


@dataclass
class SinkExtraction:
    path_records: list[dict]
    sink_mass: np.ndarray
    predicate_mass: list[dict[Predicate, float]]
    gains: list[dict[Predicate, float]]


def extract_native_fractional_sinks(model, mode: str = "round6", edges=None) -> SinkExtraction:
    """Extract pre-registered fractional label-sink mass from sklearn tree arrays."""
    n_labels = len(model.classes_)
    sink_mass = np.zeros(n_labels, dtype=float)
    predicate_mass = [defaultdict(float) for _ in range(n_labels)]
    gains = [defaultdict(float) for _ in range(n_labels)]
    records: list[dict] = []

    for tree_id, estimator in enumerate(model.estimators_):
        tree = estimator.tree_
        for label in range(n_labels):
            for key, value in directional_gains(estimator, label, model.classes_[label], mode, edges).items():
                gains[label][key] += value

        def walk(node: int, path: tuple[Predicate, ...]) -> None:
            left = int(tree.children_left[node])
            if left == _tree.TREE_LEAF:
                leaf_mass = float(tree.weighted_n_node_samples[node])
                for label, classes in enumerate(model.classes_):
                    pos = positive_index(classes)
                    probability = 0.0 if pos is None else float(tree.value[node, label, pos])
                    mass = leaf_mass * probability
                    sink_mass[label] += mass
                    for key in path:
                        predicate_mass[label][key] += mass
                    records.append({"tree": tree_id, "label": label, "mass": mass, "predicates": path})
                return
            right = int(tree.children_right[node])
            feature, threshold = int(tree.feature[node]), float(tree.threshold[node])
            walk(left, path + (predicate_key(feature, threshold, "<=", mode, edges),))
            walk(right, path + (predicate_key(feature, threshold, ">", mode, edges),))

        walk(0, tuple())
    return SinkExtraction(records, sink_mass, [dict(x) for x in predicate_mass], [dict(x) for x in gains])


def extract_br_fractional_sinks(model, mode: str = "round6", edges=None) -> SinkExtraction:
    """Extract fractional sinks from one independent forest per label."""
    n_labels = len(model.estimators_)
    sink_mass = np.zeros(n_labels, dtype=float)
    predicate_mass = [defaultdict(float) for _ in range(n_labels)]
    gains = [defaultdict(float) for _ in range(n_labels)]
    records: list[dict] = []
    for label, forest in enumerate(model.estimators_):
        classes = forest.classes_
        pos = positive_index(classes)
        for tree_id, estimator in enumerate(forest.estimators_):
            tree = estimator.tree_
            for key, value in directional_gains(estimator, 0, classes, mode, edges).items():
                gains[label][key] += value
            def walk(node: int, path: tuple[Predicate, ...]) -> None:
                left = int(tree.children_left[node])
                if left == _tree.TREE_LEAF:
                    probability = 0.0 if pos is None else float(tree.value[node, 0, pos])
                    mass = float(tree.weighted_n_node_samples[node]) * probability
                    sink_mass[label] += mass
                    for key in path:
                        predicate_mass[label][key] += mass
                    records.append({"tree": (label, tree_id), "label": label, "mass": mass, "predicates": path})
                    return
                right = int(tree.children_right[node])
                feature, threshold = int(tree.feature[node]), float(tree.threshold[node])
                walk(left, path + (predicate_key(feature, threshold, "<=", mode, edges),))
                walk(right, path + (predicate_key(feature, threshold, ">", mode, edges),))
            walk(0, tuple())
    return SinkExtraction(records, sink_mass, [dict(x) for x in predicate_mass], [dict(x) for x in gains])
