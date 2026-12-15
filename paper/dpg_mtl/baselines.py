"""Pre-registered data and feature-level coupling baselines."""

from __future__ import annotations

import numpy as np
import shap


def cosine(left, right):
    denom = np.linalg.norm(left) * np.linalg.norm(right)
    return 0.0 if denom == 0 else float(np.dot(left, right) / denom)


def phi(Y, source, target):
    return float(np.corrcoef(Y[:, source], Y[:, target])[0, 1]) if Y[:, source].std() and Y[:, target].std() else 0.0


def mdi_overlap(gains, source, target, n_features):
    vectors = []
    for label in (source, target):
        vector = np.zeros(n_features)
        for (feature, _, _), value in gains[label].items():
            vector[feature] += value
        vectors.append(vector / vector.sum() if vector.sum() else vector)
    return cosine(*vectors)


def _label_tree_dict(model, label):
    trees = []
    positive = int(np.flatnonzero(model.classes_[label] == 1)[0])
    for estimator in model.estimators_:
        tree = estimator.tree_
        trees.append({"children_left": tree.children_left, "children_right": tree.children_right,
                      "children_default": tree.children_left, "features": tree.feature,
                      "thresholds": tree.threshold, "values": tree.value[:, label, positive:positive + 1] / len(model.estimators_),
                      "node_sample_weight": tree.weighted_n_node_samples})
    return {"trees": trees}


def shap_importances(model, X_test):
    """Mean absolute TreeSHAP using an exact per-label tree-dictionary view."""
    values = []
    for label in range(len(model.classes_)):
        explainer = shap.TreeExplainer(_label_tree_dict(model, label), model_output="raw")
        explanation = explainer(X_test)
        values.append(np.abs(explanation.values).mean(axis=0))
    return np.asarray(values)
