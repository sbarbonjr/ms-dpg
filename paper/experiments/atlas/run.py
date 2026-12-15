"""Explanation atlas of PROTOCOL.md: SPF matrix and shared-predicate lifts for the nine benchmarks."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier

from dpg_mtl.data import load_openml, split_60_20_20
from dpg_mtl.metrics import active_predicates
from dpg_mtl.msdpg import MSDPG
from dpg_mtl.predicates import quantile_edges
from experiments.contracted_view.run import interval, matches
from experiments.extended_benchmarks.datasets import load_benchmark
from experiments.figstyle import DARK, RAISES_BOTH, REFERENCE, SEPARATES, TEXT_WIDTH, apply as apply_style
from experiments.postreg_explanation_followup import predicate_profile

apply_style()
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "atlas"
FIG = ROOT / "generated" / "figures" / "atlas"
FIG.mkdir(parents=True, exist_ok=True)
DATASETS = ("emotions", "scene", "yeast", "image", "birds", "genbase", "enron", "slashdot", "langlog")
TOP = 6


def load(name):
    if name in ("emotions", "scene", "yeast"):
        data = load_openml(name)
        return data.X, data.Y, list(data.feature_names), list(data.metadata["targets"])
    data = load_benchmark(name, "top8")
    return data.X, data.Y, list(data.feature_names), list(data.label_names)


def fit(name, seed):
    X, Y, features, labels = load(name)
    Xtr, Ytr, *_ = split_60_20_20(X, Y, seed)
    model = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1).fit(Xtr, Ytr)
    edges = quantile_edges(Xtr, 32)
    graph = MSDPG.from_native(model, mode="q32", edges=edges)
    binary = [len(np.unique(Xtr[:, j])) <= 2 for j in range(Xtr.shape[1])]
    return model, edges, graph, features, labels, binary


def shared(graph, a, b):
    return active_predicates(graph.gains[a]) & active_predicates(graph.gains[b])


def first_repetition(name):
    model, edges, graph, features, labels, binary = fit(name, 0)
    spf = graph.spf_matrix()
    order = [(a, b) for a in range(len(labels)) for b in range(len(labels)) if a != b]
    a, b = max(order, key=lambda p: (spf[p], -p[0], -p[1]))
    keys = shared(graph, a, b)
    lift = graph.lift()
    _, flow = graph.node_flow()
    _, _, thresholds, _ = predicate_profile(model, edges)
    rows = []
    for k in keys:
        la, lb = float(lift[k][a]), float(lift[k][b])
        kind = "co-enriching" if la > 1 and lb > 1 else ("co-depleting" if la < 1 and lb < 1 else "separating")
        feature, _, direction = k
        rows.append({"key": [int(k[0]), int(k[1]), k[2]], "feature": features[feature], "binary": bool(binary[feature]),
                     "direction": direction, "threshold": float(thresholds[k]), "lift_source": la, "lift_target": lb,
                     "mass": float(flow[k][a] + flow[k][b]), "kind": kind,
                     "interval": [float(x) for x in interval(k, edges)[2:]]})
    rows.sort(key=lambda r: -r["mass"])
    total = sum(r["mass"] for r in rows)
    return {"dataset": name, "labels": labels, "spf": spf.tolist(), "source": a, "target": b,
            "spf_pair": float(spf[a, b]), "n_shared": len(rows), "predicates": rows,
            "separating_share": sum(r["mass"] for r in rows if r["kind"] == "separating") / total if total else None}


def other_repetition(name, seed, a, b):
    _, edges, graph, *_ = fit(name, seed)
    return seed, float(graph.spf_matrix()[a, b]), [list(interval(k, edges)) for k in shared(graph, a, b)]


def predicate_text(row, latex=True):
    name = row["feature"]
    if row["binary"]:
        state = "present" if row["direction"] == ">" else "absent"
        return f"{name} {state}"
    op = ("$\\leq$" if latex else "<=") if row["direction"] == "<=" else ("$>$" if latex else ">")
    return f"{name} {op} {row['threshold']:.3g}"


def escape(text):
    for a, b in (("_", "\\_"), ("&", "\\&"), ("%", "\\%"), ("#", "\\#")):
        text = text.replace(a, b)
    return text


def short(label, n=14):
    return label if len(label) <= n else label[:n - 1] + "."


def heatmap(ax, record, full_names=False, cell=6.5, tick=7, label=8):
    labels = record["labels"] if full_names else [short(l) for l in record["labels"]]
    m = np.array(record["spf"], dtype=float)
    image = ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(m)):
        for j in range(len(m)):
            if i != j:
                ax.text(j, i, f"{m[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=cell,
                        color="white" if m[i, j] > .6 else DARK)
    ax.add_patch(plt.Rectangle((record["target"] - .5, record["source"] - .5), 1, 1, fill=False, ec=SEPARATES, lw=1.4))
    ax.set_xticks(range(len(m)), labels, rotation=55, ha="right", fontsize=tick)
    ax.set_yticks(range(len(m)), labels, fontsize=tick)
    ax.set_xlabel("target $B$", fontsize=label)
    ax.set_ylabel("source $A$", fontsize=label)
    return image


def scatter(ax, record):
    rows = record["predicates"]
    x = np.array([r["lift_source"] for r in rows]); y = np.array([r["lift_target"] for r in rows])
    mass = np.array([r["mass"] for r in rows]); size = 3 + 55 * mass / mass.max()
    colour = {"co-enriching": RAISES_BOTH, "separating": SEPARATES, "co-depleting": REFERENCE}
    for kind, c in colour.items():
        idx = [i for i, r in enumerate(rows) if r["kind"] == kind]
        ax.scatter(x[idx], y[idx], s=size[idx], color=c, alpha=.6, edgecolor="white", lw=.3, zorder=3)
    for n in range(min(TOP, len(rows))):
        ax.annotate(str(n + 1), (x[n], y[n]), xytext=(2, 2), textcoords="offset points", fontsize=7.5,
                    weight="bold", color=DARK, zorder=4)
    ax.axhline(1, color=DARK, lw=.6); ax.axvline(1, color=DARK, lw=.6)
    ax.set_xscale("log"); ax.set_yscale("log")
    ticks = [.125, .25, .5, .75, 1, 1.5, 2, 3, 4, 8, 16]
    for axis, values in ((ax.xaxis, x), (ax.yaxis, y)):
        lo, hi = min(values.min(), 1) / 1.15, max(values.max(), 1) * 1.15
        (ax.set_xlim if axis is ax.xaxis else ax.set_ylim)(lo, hi)
        chosen = [t for t in ticks if lo <= t <= hi]
        axis.set_major_locator(plt.FixedLocator(chosen))
        axis.set_major_formatter(plt.FormatStrFormatter("%g")); axis.set_minor_locator(plt.NullLocator())
    a, b = record["labels"][record["source"]], record["labels"][record["target"]]
    ax.set_xlabel(f"lift for {short(a, 22)}", fontsize=8); ax.set_ylabel(f"lift for {short(b, 22)}", fontsize=8)
    ax.tick_params(labelsize=7.5)
    ax.grid(alpha=.3)


def legend(fig):
    """Colour key of the lift panel, placed above the two panels so that their size is unchanged."""
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, alpha=.75, markersize=5, label=l)
               for c, l in ((RAISES_BOTH, "co-enriching: raises both labels"),
                            (SEPARATES, "separating: raises one, lowers the other"),
                            (REFERENCE, "co-depleting: lowers both"))]
    handles.append(plt.Line2D([], [], ls="", label="point size: decision mass"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .89), ncol=2, fontsize=7,
               frameon=False, handletextpad=.3, columnspacing=1.2, borderaxespad=0)


def plot(records):
    for name in DATASETS:
        r = records[name]
        fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.5), gridspec_kw={"wspace": .5, "width_ratios": [1, 1.1]})
        heatmap(axes[0], r); scatter(axes[1], r)
        legend(fig)
        fig.savefig(FIG / f"atlas_{name}.pdf", bbox_inches="tight"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH * .62, 2.6))
    image = heatmap(ax, records["emotions"], full_names=True, cell=8, tick=8, label=9)
    bar = fig.colorbar(image, ax=ax, fraction=.046, pad=.03)
    bar.ax.tick_params(labelsize=8)
    fig.savefig(FIG / "spf_matrix_emotions.pdf", bbox_inches="tight"); plt.close(fig)


def main():
    import sys
    if "--plot" in sys.argv:
        plot(json.loads((OUT / "atlas.json").read_text()))
        return
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    first = Parallel(n_jobs=9)(delayed(first_repetition)(n) for n in DATASETS)
    records = {r["dataset"]: r for r in first}
    jobs = [(n, s, records[n]["source"], records[n]["target"]) for n in DATASETS for s in range(1, 10)]
    for name, seed, spf_pair, intervals in Parallel(n_jobs=32)(
            delayed(lambda n, s, a, b: (n, *other_repetition(n, s, a, b)))(*j) for j in jobs):
        r = records[name]
        r.setdefault("spf_pair_repetitions", {})[seed] = spf_pair
        for row in r["predicates"]:
            mine = (row["key"][0], row["direction"], *row["interval"])
            row.setdefault("recurs_in", 0)
            row["recurs_in"] += any(matches(mine, tuple(iv)) for iv in intervals)
    (OUT / "atlas.json").write_text(json.dumps(records, indent=1))

    tables = []
    for name in DATASETS:
        r = records[name]
        fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.35), gridspec_kw={"wspace": .55, "width_ratios": [1, 1.05]})
        heatmap(axes[0], r); scatter(axes[1], r)
        legend(fig)
        fig.savefig(FIG / f"atlas_{name}.pdf", bbox_inches="tight"); plt.close(fig)
        a, b = r["labels"][r["source"]], r["labels"][r["target"]]
        total = sum(p["mass"] for p in r["predicates"])
        lines = [f"% {name}: {a} -> {b}, SPF {r['spf_pair']:.3f}, {r['n_shared']} shared, separating {r['separating_share']:.3f}, "
                 f"SPF in repetitions 1-9: " + ", ".join(f"{v:.2f}" for _, v in sorted(r['spf_pair_repetitions'].items()))]
        for n, p in enumerate(r["predicates"][:TOP], 1):
            lines.append(f"{n} & {escape(predicate_text(p))} & {p['lift_source']:.2f} & {p['lift_target']:.2f} & "
                         f"{100 * p['mass'] / total:.1f} & {p['recurs_in']} \\\\")
        tables.append("\n".join(lines))
        print(lines[0], flush=True)
    (OUT / "atlas_tables.tex").write_text("\n\n".join(tables))

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH * .62, 2.6))
    image = heatmap(ax, records["emotions"], full_names=True, cell=8, tick=8, label=9)
    bar = fig.colorbar(image, ax=ax, fraction=.046, pad=.03)
    bar.ax.tick_params(labelsize=8)
    fig.savefig(FIG / "spf_matrix_emotions.pdf", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
