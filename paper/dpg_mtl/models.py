"""Frozen native and Binary Relevance model protocol."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.multioutput import MultiOutputClassifier


GRID = [(depth, leaf, features) for depth in (None, 8, 12, 16)
        for leaf in (1, 2, 5) for features in ("sqrt", .5)]


def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def fit_matched(X_train, Y_train, X_val, Y_val, seed: int):
    native = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1).fit(X_train, Y_train)
    native_f1 = macro_f1(Y_val, native.predict(X_val))
    best = None
    for depth, leaf, features in GRID:
        base = RandomForestClassifier(n_estimators=200, random_state=seed, max_depth=depth,
                                      min_samples_leaf=leaf, max_features=features, n_jobs=-1)
        br = MultiOutputClassifier(base).fit(X_train, Y_train)
        gap = abs(macro_f1(Y_val, br.predict(X_val)) - native_f1)
        if best is None or gap < best[0]:
            best = (gap, br, (depth, leaf, features))
    return native, best[1], best[2]
