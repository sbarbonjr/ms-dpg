"""Qualitative ms-DPG illustration on the UCI *flags* data (exploratory, not registered).

Multi-label version as in MULAN: the seven colour indicators of a flag are the labels.
Features are the descriptive attributes, with the categorical codes one-hot encoded so
that predicates are readable ("religion: Muslim").  Excluded: ``colours`` (number of
colours, nearly the sum of the labels) and the colour-derived ``mainhue``, ``topleft``
and ``botright``.  Protocol as in the paper: 60/20/20 split, 200-tree native forest,
seed 0, q32 matching; the ordered pair with the highest SPF is drawn.
Outputs: generated/figures/msdpg_graph_flags.{dot,pdf,png} and a short summary on stdout.
"""
from __future__ import annotations

import math
from itertools import permutations

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from dpg_mtl.data import split_60_20_20
from dpg_mtl.metrics import active_predicates, tc
from dpg_mtl.msdpg import MSDPG
from dpg_mtl.predicates import quantile_edges
from experiments.plot_msdpg_graph import render
from experiments.postreg_explanation_followup import predicate_profile

LABELS = ["red", "green", "blue", "gold", "white", "black", "orange"]
CODES = {
    "landmass": {1: "N. America", 2: "S. America", 3: "Europe", 4: "Africa", 5: "Asia", 6: "Oceania"},
    "zone": {1: "NE", 2: "SE", 3: "SW", 4: "NW"},
    "language": {1: "English", 2: "Spanish", 3: "French", 4: "German", 5: "Slavic", 6: "other Indo-European",
                 7: "Chinese", 8: "Arabic", 9: "Japanese/Turkish/Finnish/Magyar", 10: "other"},
    "religion": {0: "Catholic", 1: "other Christian", 2: "Muslim", 3: "Buddhist", 4: "Hindu", 5: "ethnic",
                 6: "Marxist", 7: "other"},
}
COUNTS = ["bars", "stripes", "circles", "crosses", "saltires", "quarters", "sunstars"]
BINARY = ["crescent", "triangle", "icon", "animate", "text"]
CONTINUOUS = {"area": "area (10³ km²)", "population": "population (millions)"}


def load_flags():
    frame = fetch_openml(data_id=285, as_frame=True, parser="auto").frame
    frame.columns = [c.lstrip("0123456789") for c in frame.columns]     # '1landmass' -> 'landmass'
    Y = frame[LABELS].astype(int).to_numpy()
    cols, names = [], []
    for var, codes in CODES.items():
        values = frame[var].astype(int)
        for code, label in codes.items():
            cols.append((values == code).astype(float).to_numpy())
            names.append(f"{var}={label}")
    for var in list(CONTINUOUS) + COUNTS + BINARY:
        cols.append(frame[var].astype(float).to_numpy())
        names.append(var)
    return np.column_stack(cols), Y, names


def make_label_fn(names, thresholds):
    def label(key):
        feature, _, direction = key
        name, t = names[feature], thresholds[key]
        if "=" in name:                                      # one-hot category
            var, value = name.split("=")
            return f"{var}: {value}" if direction == ">" else f"{var}: not {value}"
        if name in BINARY:
            return name if direction == ">" else f"no {name}"
        if name in COUNTS:                                   # integer counts: thresholds lie between integers
            ge = '<FONT FACE="Latin Modern Math">&#8805;</FONT>'
            le = '<FONT FACE="Latin Modern Math">&#8804;</FONT>'
            return (f"{name} {ge} {math.floor(t) + 1}" if direction == ">" else f"{name} {le} {math.floor(t)}")
        op = "&gt;" if direction == ">" else '<FONT FACE="Latin Modern Math">&le;</FONT>'
        return f"{CONTINUOUS[name]} {op} {t:,.0f}"
    return label


def main():
    X, Y, names = load_flags()
    Xtr, Ytr, Xv, Yv, Xte, Yte = split_60_20_20(X, Y, 0)
    model = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1).fit(Xtr, Ytr)
    print("n_train", len(Xtr), "test macro-F1", round(f1_score(Yte, model.predict(Xte), average="macro",
                                                               zero_division=0), 3))
    edges = quantile_edges(Xtr, 32)
    g = MSDPG.from_native(model, mode="q32", edges=edges)
    ex = g.extraction()
    spf = {(a, b): tc(ex.path_records, ex.gains, a, b) for a, b in permutations(range(len(LABELS)), 2)}
    ranking = sorted(spf.items(), key=lambda x: -x[1])
    print("top ordered pairs by SPF:", [(f"{LABELS[a]}->{LABELS[b]}", round(v, 3)) for (a, b), v in ranking[:5]])
    (source, target), value = ranking[0]
    shared = active_predicates(g.gains[source]) & active_predicates(g.gains[target])
    print(f"chosen {LABELS[source]}->{LABELS[target]} SPF={value:.3f}, shared active predicates={len(shared)}")
    _, _, thresholds, _ = predicate_profile(model, edges)
    print(render(g, source, target, LABELS, make_label_fn(names, thresholds), stem="msdpg_graph_flags",
                 n_nodes=14, min_transition=.2, max_column=4, forward_only=True))


if __name__ == "__main__":
    main()
