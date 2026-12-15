"""Numerical checks of the candidate theoretical results against the repository code."""
from collections import defaultdict
from itertools import permutations

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble._forest import _generate_sample_indices
from sklearn.tree import DecisionTreeClassifier

from dpg_mtl.baselines import cosine, mdi_overlap, phi, shap_importances
from dpg_mtl.data import load_openml, split_60_20_20
from dpg_mtl.metrics import active_predicates, tc
from dpg_mtl.msdpg import MSDPG
from dpg_mtl.predicates import quantile_edges
from dpg_mtl.sinks import extract_br_fractional_sinks, extract_native_fractional_sinks


class BR:
    """Minimal one-forest-per-label container with the attribute the extractor needs."""
    def __init__(self, X, Y, **kw):
        self.estimators_ = [RandomForestClassifier(**kw).fit(X, Y[:, l]) for l in range(Y.shape[1])]


def counts(est, n):
    return np.bincount(_generate_sample_indices(est.random_state, n, n), minlength=n)


def data():
    ds = load_openml("emotions")
    xtr, ytr, *_ = split_60_20_20(ds.X, ds.Y, 0)
    return xtr, ytr


def mirror(key):
    return (key[0], key[1], ">" if key[2] == "<=" else "<=")


def t1_mass(X, Y):
    m = RandomForestClassifier(n_estimators=50, random_state=0).fit(X, Y)
    g = MSDPG.from_native(m, mode="round6")
    e = g.extraction()
    expected = sum((counts(t, len(X))[:, None] * Y).sum(0) for t in m.estimators_)
    print("T1a sink mass = in-bag positive count, max abs err:", np.abs(e.sink_mass - expected).max())
    # Prediction recovered from (w_r, m(r, S_l)) of the reached leaves.
    proba = np.stack([p[:, 1] for p in m.predict_proba(X[:100])], 1)
    rec = np.zeros_like(proba)
    for t in m.estimators_:
        leaves = t.apply(X[:100])
        tr = t.tree_
        for l in range(Y.shape[1]):
            w = tr.weighted_n_node_samples[leaves]
            mass = w * tr.value[leaves, l, 1]
            rec[:, l] += (mass / w) / len(m.estimators_)
    print("T1b prediction from m/w, max abs err:", np.abs(proba - rec).max())
    # Label-specific flow conservation, per predicate, from the trace index.
    inflow = defaultdict(lambda: np.zeros(g.n_labels))
    outflow = defaultdict(lambda: np.zeros(g.n_labels))
    for tr in g.traces:
        mass = tr.weight * tr.probabilities
        for i, v in enumerate(tr.predicates):
            inflow[v] += mass   # from the previous predicate or from the tree root
            outflow[v] += mass  # to the next predicate or to the label sink
    src = sum(tr.weight * tr.probabilities for tr in g.traces if tr.predicates)
    print("T1c source mass equals sink mass, max abs err:", np.abs(src - e.sink_mass).max())
    # Edge-based version: rebuild edges, check in = out at each predicate.
    edge_in, edge_out = defaultdict(lambda: np.zeros(g.n_labels)), defaultdict(lambda: np.zeros(g.n_labels))
    for tr in g.traces:
        mass = tr.weight * tr.probabilities
        path = list(tr.predicates)
        if not path:
            continue
        edge_in[path[0]] += mass
        for a, b in zip(path, path[1:]):
            edge_out[a] += mass
            edge_in[b] += mass
        edge_out[path[-1]] += mass
    print("T1d in-flow = out-flow per predicate, max abs err:",
          max(np.abs(edge_in[v] - edge_out[v]).max() for v in edge_in))


def t2_complement(X, Y):
    b = 1
    Y2 = Y.copy()
    Y2[:, b] = 1 - Y2[:, b]
    for name, mk, ext in [
        ("native", lambda y: RandomForestClassifier(n_estimators=50, random_state=3).fit(X, y), extract_native_fractional_sinks),
        ("BR", lambda y: BR(X, y, n_estimators=50, random_state=3), extract_br_fractional_sinks)]:
        m1, m2 = mk(Y), mk(Y2)
        trees = lambda m: m.estimators_ if name == "native" else m.estimators_[b].estimators_
        same = all(np.array_equal(a.tree_.feature, c.tree_.feature) and np.array_equal(a.tree_.threshold, c.tree_.threshold)
                   for a, c in zip(trees(m1), trees(m2)))
        r1, r2 = ext(m1, "round6"), ext(m2, "round6")
        g1, g2 = r1.gains[b], r2.gains[b]
        mirrored = set(map(mirror, g1)) == set(g2) and all(abs(g1[k] - g2[mirror(k)]) < 1e-6 for k in g1)
        act = set(map(mirror, active_predicates(g1))) == active_predicates(g2)
        print(f"T2 {name}: identical structure {same}; gains mirrored {mirrored}; active set mirrored {act}; "
              f"|phi| {abs(phi(Y, 0, b)):.6f}/{abs(phi(Y2, 0, b)):.6f}; "
              f"SPF(0->1) {tc(r1.path_records, r1.gains, 0, b):.3f}/{tc(r2.path_records, r2.gains, 0, b):.3f}")
        if name == "native":
            s1, s2 = shap_importances(m1, X[:60]), shap_importances(m2, X[:60])
            print("   mean|TreeSHAP| max abs diff:", np.abs(s1 - s2).max())


def t3_same_y():
    rng = np.random.default_rng(1)
    n = 4000
    ya, yb = rng.integers(0, 2, n), rng.integers(0, 2, n)
    Y = np.c_[ya, yb]
    X1 = np.c_[(ya | yb).astype(float)]
    X2 = np.c_[ya.astype(float), yb.astype(float)]
    for name, X in [("z=OR", X1), ("z_A,z_B", X2)]:
        m = RandomForestClassifier(n_estimators=20, max_depth=1, bootstrap=False, max_features=None, random_state=0).fit(X, Y)
        r = extract_native_fractional_sinks(m)
        print(f"T3 {name}: SPF(A->B) {tc(r.path_records, r.gains, 0, 1):.3f} SPF(B->A) {tc(r.path_records, r.gains, 1, 0):.3f}",
              "active", [active_predicates(g) for g in r.gains])


def t4_lift(X, Y):
    m = RandomForestClassifier(n_estimators=50, random_state=0).fit(X, Y)
    g = MSDPG.from_native(m, mode="round6")
    W, F = g.node_flow()
    total = sum(tr.weight for tr in g.traces)
    pi = g.extraction().sink_mass / total
    # joint positive and joint negative in-bag mass along each predicate
    worst_bound, worst_identity = -np.inf, 0
    A, B = 0, 1
    both, neither = defaultdict(float), defaultdict(float)
    for k, t in enumerate(m.estimators_):
        c = counts(t, len(X))
        leaves = t.apply(X)
        jb = np.bincount(leaves, weights=c * Y[:, A] * Y[:, B], minlength=t.tree_.node_count)
        jn = np.bincount(leaves, weights=c * (1 - Y[:, A]) * (1 - Y[:, B]), minlength=t.tree_.node_count)
        for tr, leaf in zip([x for x in g.traces if x.tree == k], leaves_of(t)):
            for v in set(tr.predicates):
                both[v] += jb[leaf]
                neither[v] += jn[leaf]
    for v in W:
        lhs = (F[v][A] + F[v][B]) / W[v]
        worst_bound = max(worst_bound, lhs - 1 - both[v] / W[v])
        worst_identity = max(worst_identity, abs(lhs - (1 + (both[v] - neither[v]) / W[v])))
    print("T4a lift identity max abs err:", worst_identity, " bound slack max (<=0 required):", worst_bound)
    # mean-one over a partition: forest of stumps, where every trace has exactly one predicate
    s = RandomForestClassifier(n_estimators=30, max_depth=1, random_state=0).fit(X, Y)
    g2 = MSDPG.from_native(s, mode="round6")
    W2, F2 = g2.node_flow()
    tot = sum(tr.weight for tr in g2.traces)
    p2 = g2.extraction().sink_mass / tot
    vals = sum(W2[v] * (F2[v] / W2[v]) / p2 for v in W2) / tot
    print("T4b mass-weighted mean lift over a partition (should be 1):", np.round(vals, 8))
    # exclusive labels
    Yx = np.c_[Y[:, 0], Y[:, 1] * (1 - Y[:, 0])]
    e = RandomForestClassifier(n_estimators=50, random_state=0).fit(X, Yx)
    ge = MSDPG.from_native(e, mode="round6")
    We, Fe = ge.node_flow()
    print("T4c exclusive labels, max (F_A+F_B)/W (<=1 required):", max((Fe[v][0] + Fe[v][1]) / We[v] for v in We))


def leaves_of(t):
    """Leaf ids in the depth-first order used by MSDPG._add_tree."""
    tr = t.tree_
    out = []
    def walk(n):
        if tr.children_left[n] == -1:
            if tr.weighted_n_node_samples[n] > 0:
                out.append(n)
            return
        walk(tr.children_left[n]); walk(tr.children_right[n])
    walk(0)
    return out


def additive(n, alpha, beta, m, rng):
    S = rng.choice([-1.0, 1.0], size=(n, 1 + 2 * m))
    pa = .5 + alpha * S[:, 0] + beta * S[:, 1:1 + m].sum(1)
    pb = .5 + alpha * S[:, 0] + beta * S[:, 1 + m:].sum(1)
    return S, np.c_[rng.random(n) < pa, rng.random(n) < pb].astype(int)


def t5_gap():
    rng = np.random.default_rng(0)
    for alpha, beta, m in [(.2, .25, 1), (.1, .12, 3)]:
        X, Y = additive(200_000, alpha, beta, m, rng)
        print(f"T5 alpha={alpha} beta={beta} m={m}: predicted native SPF at depth 1 = {.5 + alpha}; BR 0 up to depth {m}")
        for depth in range(1, m + 4):
            kw = dict(n_estimators=20, max_depth=depth, max_features=None, random_state=0, n_jobs=8)
            nat = RandomForestClassifier(**kw).fit(X, Y)
            br = BR(X, Y, **kw)
            rn, rb = extract_native_fractional_sinks(nat), extract_br_fractional_sinks(br)
            root = {int(t.tree_.feature[0]) for t in nat.estimators_}
            brroot = [{int(t.tree_.feature[0]) for t in f.estimators_} for f in br.estimators_]
            used = [{int(f) for t in forest.estimators_ for f in t.tree_.feature if f >= 0} for forest in br.estimators_]
            print(f"   depth {depth}: native SPF {tc(rn.path_records, rn.gains, 0, 1):.3f}  BR SPF {tc(rb.path_records, rb.gains, 0, 1):.3f}  "
                  f"native roots {root}  BR roots {brroot}  BR uses shared feature {[0 in u for u in used]}")


def t5_d1():
    """D1 population: exact gains on a dense grid of thresholds; noise scaling."""
    def dg(pl, pr, Pl):
        return 2 * Pl * (1 - Pl) * (pl - pr) ** 2
    rng = np.random.default_rng(0)
    n = 4_000_000
    x = rng.normal(size=(n, 3))
    for eps in (0, .05):
        y0 = ((x[:, 0] > 0) & (x[:, 1] > 0)).astype(float)
        y1 = ((x[:, 0] > 0) & (x[:, 2] > 0)).astype(float)
        p0 = eps + (1 - 2 * eps) * y0
        p1 = eps + (1 - 2 * eps) * y1
        best = {}
        for j in range(3):
            o = np.argsort(x[:, j])[::1]
            def scan(p):
                c = np.cumsum(p[o])
                k = np.arange(1, n + 1)
                pl = c[:-1] / k[:-1]
                pr = (c[-1] - c[:-1]) / (n - k[:-1])
                return dg(pl, pr, k[:-1] / n)
            g0, g1 = scan(p0), scan(p1)
            avg = (g0 + g1) / 2
            i = np.argmax(avg)
            best[j] = (avg[i], x[o[i], j], g0.max(), g1.max())
        print(f"T5-D1 eps={eps}: (avg gain max, argmax t, max g0, max g1) by feature:",
              {k: tuple(round(float(v), 4) for v in b) for k, b in best.items()},
              f" theory x0: {(1 - 2 * eps) ** 2 / 8:.4f}, x1/x2 avg: {(1 - 2 * eps) ** 2 / 16:.4f}")


def t6_one(name, seed, version):
    ds = load_openml(name)
    xtr, ytr, *_ = split_60_20_20(ds.X, ds.Y, seed)
    if version == "independent":
        rng = np.random.default_rng(100_000 + seed)
        ytr = np.column_stack([rng.permutation(ytr[:, j]) for j in range(ytr.shape[1])])
    edges = quantile_edges(xtr, 32)
    m = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1).fit(xtr, ytr)
    r = extract_native_fractional_sinks(m, "q32", edges)
    act = [active_predicates(g) for g in r.gains]
    by = defaultdict(list)
    for rec in r.path_records:
        if rec["mass"] > 0:
            by[rec["label"]].append((rec["mass"], rec["predicates"]))
    actual, pred = [], []
    for a, b in permutations(range(ytr.shape[1]), 2):
        c = act[a] & act[b]
        mass = np.array([x[0] for x in by[b]])
        lens = np.array([len(x[1]) for x in by[b]], float)
        hit = np.array([sum(p in c for p in x[1]) for x in by[b]], float)
        any_hit = (hit > 0).astype(float)
        actual.append((mass * any_hit).sum() / mass.sum())
        q = (mass * hit).sum() / (mass * lens).sum()
        D = (mass * lens).sum() / mass.sum()
        pred.append(1 - (1 - q) ** D)
    actual, pred = np.array(actual), np.array(pred)
    return name, seed, version, np.median(actual), np.median(pred), spearmanr(actual, pred).statistic


def t6():
    rows = Parallel(n_jobs=8)(delayed(t6_one)(n, s, v) for n in ("emotions", "scene", "yeast") for s in range(3)
                              for v in ("observed", "independent"))
    print("T6 depth model. Pre-set criterion: |median actual - predicted| <= .05 for all rows AND rank corr >= .9")
    ok = True
    for r in rows:
        good = abs(r[3] - r[4]) <= .05 and r[5] >= .9
        ok &= good
        print(f"   {r[0]:9s} seed {r[1]} {r[2]:12s} actual {r[3]:.3f} predicted {r[4]:.3f} rho {r[5]:.3f} {'ok' if good else 'FAIL'}")
    print("T6 verdict:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    X, Y = data()
    t1_mass(X, Y)
    t2_complement(X, Y)
    t3_same_y()
    t4_lift(X, Y)
    t5_gap()
    t5_d1()
    t6()
