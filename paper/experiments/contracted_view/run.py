"""E6 of PROTOCOL.md: coverage and stability of the contracted views of the two case studies."""
from __future__ import annotations

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from dpg_mtl.data import load_openml, split_60_20_20
from dpg_mtl.metrics import active_predicates
from dpg_mtl.msdpg import MSDPG
from dpg_mtl.predicates import quantile_edges
from experiments.flags_illustration import LABELS as FLAG_LABELS, load_flags

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "contracted_view"
N_NODES = 14
CLASSES = {(1, 1): "both", (1, 0): "source only", (0, 1): "target only", (0, 0): "neither"}


def cases():
    emotions = load_openml("emotions")
    yield "emotions", emotions.X, emotions.Y, list(emotions.metadata["targets"]), 4, 3
    X, Y, _ = load_flags()
    yield "flags", X, Y, FLAG_LABELS, FLAG_LABELS.index("white"), FLAG_LABELS.index("blue")


def interval(key, edges):
    feature, b, direction = key
    e = edges[feature]
    return feature, direction, (e[b - 1] if b > 0 else -np.inf), (e[b] if b < len(e) else np.inf)


def matches(a, b):
    return a[0] == b[0] and a[1] == b[1] and a[2] <= b[3] and b[2] <= a[3]


def matched_jaccard(left, right):
    if not left and not right:
        return np.nan
    used, inter = set(), 0
    for a in left:
        for j, b in enumerate(right):
            if j not in used and matches(a, b):
                used.add(j)
                inter += 1
                break
    return inter / (len(left) + len(right) - inter)


def lift_class(la, lb):
    if la > 1 and lb > 1:
        return "co-enriching"
    if (la - 1) * (lb - 1) < 0:
        return "separating"
    return "neither"


def view(X, Y, seed, source, target):
    Xtr, Ytr, *_ = split_60_20_20(X, Y, seed)
    model = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1).fit(Xtr, Ytr)
    edges = quantile_edges(Xtr, 32)
    g = MSDPG.from_native(model, mode="q32", edges=edges)
    shared = active_predicates(g.gains[source]) & active_predicates(g.gains[target])
    mass = defaultdict(float)
    for t in g.traces:
        for key in set(t.predicates) & shared:
            mass[key] += t.weight * (t.probabilities[source] + t.probabilities[target])
    lift = g.lift()
    score = {k: m * min(lift[k][source], lift[k][target]) for k, m in mass.items()
             if lift[k][source] > 1 and lift[k][target] > 1}
    keep = set(sorted(score, key=score.get, reverse=True)[:N_NODES])

    label_mass = {lab: 0.0 for lab in (source, target)}
    covered = {lab: 0.0 for lab in (source, target)}
    class_w, omitted = defaultdict(float), defaultdict(float)
    for t in g.traces:
        hit = bool(set(t.predicates) & keep)
        c = (int(t.probabilities[source] >= .5), int(t.probabilities[target] >= .5))
        class_w[c] += t.weight
        omitted[c] += 0.0 if hit else t.weight
        for lab in (source, target):
            label_mass[lab] += t.weight * t.probabilities[lab]
            covered[lab] += t.weight * t.probabilities[lab] if hit else 0.0
    total = sum(class_w.values())
    spf = float(g.spf_matrix()[source, target])
    record = {
        "seed": seed, "spf": spf, "n_shared": len(shared), "n_coenriching": len(score), "n_shown": len(keep),
        "n_predicates": len(g.predicate_nodes()),
        "coverage_source": covered[source] / label_mass[source], "coverage_target": covered[target] / label_mass[target],
        "class_share": {CLASSES[c]: class_w[c] / total for c in CLASSES},
        "class_omitted": {CLASSES[c]: (omitted[c] / class_w[c] if class_w[c] else np.nan) for c in CLASSES},
    }
    shown = [interval(k, edges) for k in keep]
    active = {k: (interval(k, edges), lift_class(lift[k][source], lift[k][target]), mass[k]) for k in shared}
    return record, shown, active


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, X, Y, labels, source, target in cases():
        print(name, labels[source], "->", labels[target], flush=True)
        records, shown, active = [], [], []
        for seed in range(10):
            r, s, a = view(X, Y, seed, source, target)
            records.append(r)
            shown.append(s)
            active.append(a)
        pairs = list(combinations(range(10), 2))
        jac = [matched_jaccard(shown[i], shown[j]) for i, j in pairs]
        fjac = [len({(a[0], a[1]) for a in shown[i]} & {(b[0], b[1]) for b in shown[j]})
                / len({(a[0], a[1]) for a in shown[i]} | {(b[0], b[1]) for b in shown[j]}) for i, j in pairs]
        recurrence_shown = [sum(any(matches(p, q) for q in shown[r]) for r in range(1, 10)) for p in shown[0]]
        recurrence_active = [sum(any(matches(p, v[0]) for v in active[r].values()) for r in range(1, 10))
                             for p in shown[0]]
        agree, weight = 0.0, 0.0
        for key, (iv, cls, m) in active[0].items():
            for r in range(1, 10):
                found = [v for v in active[r].values() if matches(iv, v[0])]
                if found:
                    best = max(found, key=lambda v: v[2])           # the matching predicate with most mass
                    agree += m * (best[1] == cls)
                    weight += m
        summary[name] = {
            "pair": f"{labels[source]} -> {labels[target]}", "repetitions": records,
            "jaccard_shown": {"median": float(np.nanmedian(jac)), "min": float(np.nanmin(jac)), "max": float(np.nanmax(jac))},
            "jaccard_feature_direction": {"median": float(np.median(fjac)), "min": float(np.min(fjac)),
                                          "max": float(np.max(fjac))},
            "recurrence_of_figure_predicates_shown": recurrence_shown,
            "recurrence_of_figure_predicates_active": recurrence_active,
            "lift_class_agreement_mass_weighted": agree / weight if weight else None,
        }
        print(json.dumps({k: v for k, v in summary[name].items() if k != "repetitions"}, indent=1), flush=True)
        for r in records:
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                   if k not in ("class_share", "class_omitted")},
                  {k: round(v, 3) for k, v in r["class_omitted"].items()}, flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
