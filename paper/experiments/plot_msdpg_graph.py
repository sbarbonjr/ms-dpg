"""Graph view of the ms-DPG for one label pair, rendered with Graphviz (DPG style).

The view keeps the k executed root-to-leaf traces that carry the most mass into the two
sinks among those passing through a predicate active for both labels, merges their
predicates as in the ms-DPG, and draws the executed transitions and the fractional
leaf-to-sink edges.  Shared active predicates are shaded.
"""
from __future__ import annotations

import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from dpg_mtl.data import load_openml, split_60_20_20
from dpg_mtl.metrics import active_predicates
from dpg_mtl.msdpg import MSDPG
from dpg_mtl.predicates import quantile_edges
from experiments.postreg_explanation_followup import predicate_profile

ROOT = Path(__file__).resolve().parents[1]
CLUSTER = ('style="dashed,rounded"; color="#9aa5b1"; penwidth=0.8; fontname="LMRoman10"; '
           'fontsize=14; labeljust=l; margin=8;')
OUT = ROOT / "generated" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def label_text(key, feature_names, thresholds):
    feature, _, direction = key
    parts = feature_names[feature].split("_")
    desc = f"MFCC {parts[-1]}" if "MFCC" in parts else parts[-1]
    op = '<FONT FACE="Latin Modern Math">&le;</FONT>' if direction == "<=" else "&gt;"  # HTML-like labels
    return f"{desc} ({parts[0]}) {op} {thresholds[key]:.3g}"


def render(g, source, target, names, label_fn, n_nodes=8, min_transition=.25, class_edges=1, max_column=2, forward_only=False,
           min_class=.2, stem="msdpg_graph_emotions"):
    """Contracted ms-DPG with three layers: shared predicates -> classes -> label sinks.

    Predicates are the n_nodes shared active predicates of highest mass; an edge u -> v
    aggregates the traces that reach v after u, possibly through omitted predicates.  Each
    leaf is assigned to the class (labelset of the pair) it predicts, 1[p_l >= .5]; with
    pure leaves this is exact.  An edge u -> class carries the mass of the traces whose last
    displayed predicate is u and whose leaf predicts that class, and every class routes
    w * p_l to the sink of label l, as in Eq. (fractional-mass).  Class nodes name the
    labelset in terms of the original labels and show the most frequent full labelset.
    """
    shared = active_predicates(g.gains[source]) & active_predicates(g.gains[target])
    mass = defaultdict(float)
    for t in g.traces:
        for key in set(t.predicates) & shared:
            mass[key] += t.weight * (t.probabilities[source] + t.probabilities[target])
    # Selection rule: co-enriching shared predicates (lift > 1 for both labels), ranked by
    # mass x the smaller of the two lifts, so broad conditions with lift ~1 are not preferred.
    lift = g.lift()
    score = {k: m * min(lift[k][source], lift[k][target]) for k, m in mass.items()
             if lift[k][source] > 1 and lift[k][target] > 1}
    keep = set(sorted(score, key=score.get, reverse=True)[:n_nodes])
    print("selected:", len(keep), "of", len(score), "co-enriching /", len(shared), "shared")
    depth_sum, depth_w = defaultdict(float), defaultdict(float)
    for t in g.traces:
        for pos, key in enumerate(t.predicates):
            if key in keep:
                depth_sum[key] += t.weight * pos
                depth_w[key] += t.weight
    # Columns follow the mean depth of a predicate in the trees: <1, 1-2, >=2.
    base = min(int(depth_sum[k] / depth_w[k]) for k in keep)     # columns relative to the shallowest predicate
    column = {k: min(int(depth_sum[k] / depth_w[k]) - base, max_column) for k in keep}
    edges = defaultdict(float)
    to_class = defaultdict(float)
    class_w = defaultdict(float)
    class_sink = defaultdict(float)
    full_sets = defaultdict(lambda: defaultdict(float))
    omitted = defaultdict(float)     # class mass of traces that pass through no displayed predicate
    for t in g.traces:
        c = (int(t.probabilities[source] >= .5), int(t.probabilities[target] >= .5))
        class_w[c] += t.weight
        if not set(t.predicates) & keep:
            omitted[c] += t.weight
        for lab in (source, target):
            class_sink[(c, lab)] += t.weight * t.probabilities[lab]
        full_sets[c][tuple(int(q >= .5) for q in t.probabilities)] += t.weight
        seq = [k for k in t.predicates if k in keep]
        if not seq:
            continue
        for a, b in zip(seq, seq[1:]):
            if a != b:
                edges[(a, b)] += t.weight
        to_class[(seq[-1], c)] += t.weight
    top_t = max(edges.values()) if edges else 1.0
    edges = {e: w for e, w in edges.items() if w >= min_transition * top_t}
    top_c = max(w for (u, c), w in to_class.items() if c != (0, 0))
    # Per predicate, keep its strongest class edge, and drop edges below min_class of the strongest.
    best = defaultdict(list)
    for (u, c), w in to_class.items():
        if c != (0, 0):          # the class "neither label" reaches no sink; its edges are not drawn
            best[u].append((w, c))
    to_class = {(u, c): w for u, lst in best.items() for w, c in sorted(lst, reverse=True)[:class_edges]
                if w >= min_class * top_c}
    total_w = sum(class_w.values())
    sink_total = {lab: sum(tr.weight * tr.probabilities[lab] for tr in g.traces) for lab in (source, target)}
    top_s = max(class_sink.values())
    _, flow = g.node_flow()
    ids = {n: f"n{i}" for i, n in enumerate(sorted(keep, key=str))}
    math = lambda x: f'<FONT FACE="Latin Modern Math">{x}</FONT>'
    a_name, b_name = names[source], names[target]
    class_title = {(1, 1): f"{a_name} and {b_name}", (1, 0): f"{a_name} only",
                   (0, 1): f"{b_name} only", (0, 0): "neither label"}
    lines = ['digraph G {', 'rankdir=LR; nodesep=0.1; ranksep=0.28; splines=true; outputorder=edgesfirst;',
             'newrank=true; compound=true;', 'pad=0.05;',
             'node [shape=box, style="rounded,filled", fontname="LMRoman10", fontsize=16, '
             'height=0.3, margin="0.07,0.03", color="#102a43", penwidth=0.6, fillcolor="#dbe6f1"];',
             'edge [fontname="LMRoman10", fontsize=11, arrowsize=0.55, color="#9aa5b1"];',
             'subgraph cluster_pred { ' + CLUSTER + ' label=<<I>Executed predicate structure</I> (shared active predicates)>;']
    for n, i in ids.items():
        share = " | ".join(f"{100 * flow[n][lab] / sink_total[lab]:.1f}%" for lab in (source, target))
        lines.append(f'{i} [label=<{label_fn(n)}<BR/>'
                     f'<FONT POINT-SIZE="14.5">{share}</FONT>>];')
    cols = sorted(set(column.values()))
    lines.append('omit [label=<<FONT FACE="Latin Modern Math">&#8943;</FONT> omitted predicates>, '
                 'style="dashed,rounded", fillcolor="white", color="#9aa5b1", fontcolor="#486581"];')
    for c in cols:
        members = [ids[k] for k in keep if column[k] == c] + (["omit"] if c == max(cols) else [])
        lines.append('{ rank=same; ' + " ".join(members) + ' }')
    for c0, c1 in zip(cols, cols[1:]):
        a = next(ids[k] for k in sorted(keep, key=str) if column[k] == c0)
        b = next(ids[k] for k in sorted(keep, key=str) if column[k] == c1)
        lines.append(f'{a} -> {b} [style=invis, weight=10];')
    lines.append('}')
    lines.append('subgraph cluster_leaf { ' + CLUSTER + ' label=<<I>Classes</I> (labelset stored by the leaf)>;')
    for c in ((1, 1), (1, 0), (0, 1), (0, 0)):
        full, fw = max(full_sets[c].items(), key=lambda x: x[1])
        members = ", ".join(n for n, bit in zip(names, full) if bit) or "no label"
        fill = "white" if c != (0, 0) else "#eef0f2"
        lines.append(f'c{c[0]}{c[1]} [shape=box, style="rounded,filled", fillcolor="{fill}", fontsize=16, '
                     f'label=<<B>{class_title[c]}</B><BR/>'
                     f'<FONT POINT-SIZE="14">{{{members}}}</FONT>>];')
        print(f"  {class_title[c]}: top labelset {100 * fw / class_w[c]:.0f}% of class, "
              f"{100 * omitted[c] / class_w[c]:.0f}% via omitted predicates")
        print(class_title[c], f"{100 * class_w[c] / total_w:.1f}% of mass")
    lines.append('{ rank=same; c11; c10; c01; c00; }')
    lines.append('}')
    last_col = next(ids[k] for k in sorted(keep, key=str) if column[k] == max(column.values()))
    lines.append(f'{last_col} -> c11 [style=invis, weight=10];')
    lines.append(f'c11 -> s{source} [style=invis, weight=10];')
    lines.append('{ rank=same;')
    for lab in (source, target):
        lines.append(f's{lab} [label=<sink <I>S</I><SUB>{lab}</SUB><BR/>{names[lab]}>, fillcolor="#102a43", '
                     f'fontcolor="white"];')
    lines.append('}')
    for (a, b), w in sorted(edges.items(), key=lambda x: x[1]):
        if forward_only and column[b] < column[a]:
            continue                      # draw paths left to right: shallower -> equal or deeper column
        # Transitions do not create columns, so the predicate layer stays compact.
        lines.append(f'{ids[a]} -> {ids[b]} [penwidth={0.6 + 2.4 * w / top_t:.2f}, constraint=false];')
    for (u, c), w in sorted(to_class.items(), key=lambda x: x[1]):
        color = "#486581" if c != (0, 0) else "#c3cbd4"
        lines.append(f'{ids[u]} -> c{c[0]}{c[1]} [penwidth={0.6 + 2.4 * w / top_c:.2f}, color="{color}"];')
    for c in ((1, 1), (1, 0), (0, 1), (0, 0)):
        lines.append(f'omit -> c{c[0]}{c[1]} [style=dashed, color="#9aa5b1", penwidth=0.9];')
    for (c, lab), m in class_sink.items():
        if m > 0:
            lines.append(f'c{c[0]}{c[1]} -> s{lab} [penwidth={0.6 + 2.4 * m / top_s:.2f}, color="#102a43"];')
    lines.append("}")
    dot = OUT / f"{stem}.dot"
    dot.write_text("\n".join(lines))
    for fmt in ("pdf", "png"):
        args = ["dot", f"-T{fmt}", str(dot), "-o", str(OUT / f"{stem}.{fmt}")]
        if fmt == "png":
            args.insert(1, "-Gdpi=220")
        subprocess.run(args, check=True)
    return len(keep), len(edges), len(to_class)


def main():
    ds = load_openml("emotions")
    Xtr, Ytr, *_ = split_60_20_20(ds.X, ds.Y, 0)
    model = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1).fit(Xtr, Ytr)
    edges = quantile_edges(Xtr, 32)
    g = MSDPG.from_native(model, mode="q32", edges=edges)
    _, _, thresholds, _ = predicate_profile(model, edges)
    print(render(g, 4, 3, ds.metadata["targets"], lambda k: label_text(k, ds.feature_names, thresholds),
                 n_nodes=14, min_transition=.2, class_edges=1, max_column=3, forward_only=True))


if __name__ == "__main__":
    main()
