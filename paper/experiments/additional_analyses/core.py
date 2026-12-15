"""Array form of the ms-DPG and the measures of PROTOCOL.md.

A compiled forest holds the traces as a sparse trace-by-predicate matrix, so that SPF and the
alternatives for all ordered pairs are matrix products. Checked against MSDPG in checks().
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, permutations

import numba as nb
import numpy as np
import scipy.sparse as sp
from sklearn.ensemble._forest import _generate_sample_indices

from dpg_mtl.gain import positive_index
from dpg_mtl.predicates import quantile_edges  # noqa: F401  (re-exported)


@dataclass
class TreeView:
    left: np.ndarray
    right: np.ndarray
    feature: np.ndarray
    threshold: np.ndarray
    weight: np.ndarray          # in-bag node weight
    values: np.ndarray          # node x label, positive fraction (0 for labels the tree does not predict)
    labels: np.ndarray          # labels predicted by the tree
    edge: np.ndarray            # id of the predicate leading to each node (-1 at the root)
    leaves: np.ndarray          # leaf node ids in trace order
    estimator: object


@dataclass
class Compiled:
    trees: list
    M: sp.csr_matrix            # traces x predicates, distinct predicates of each trace
    offset: np.ndarray          # first trace of each tree
    keys: list
    n_labels: int
    length: np.ndarray          # trace lengths with multiplicity


@nb.njit(cache=True)
def _paths(left, right, edge):
    """Leaves in depth-first order with the predicate ids of their paths."""
    n = len(left)
    parent = np.full(n, -1, np.int64)
    depth = np.zeros(n, np.int64)
    for u in range(n):
        if left[u] >= 0:
            parent[left[u]] = u
            parent[right[u]] = u
    total = 0
    count = 0
    for u in range(n):
        if u:
            depth[u] = depth[parent[u]] + 1
        if left[u] < 0:
            total += depth[u]
            count += 1
    leaves = np.empty(count, np.int64)
    indptr = np.zeros(count + 1, np.int64)
    ids = np.empty(total, np.int64)
    c = 0
    pos = 0
    for u in range(n):
        if left[u] < 0:
            leaves[c] = u
            v = u
            while v != 0:
                ids[pos] = edge[v]
                pos += 1
                v = parent[v]
            c += 1
            indptr[c] = pos
    return leaves, indptr, ids


def compile_forest(model, edges, binary_relevance=False, max_trees=None):
    key_id: dict = {}
    trees, rows_ptr, rows_ids, offset = [], [np.zeros(1, np.int64)], [], [0]
    if binary_relevance:
        groups = [(np.array([l]), f.estimators_[:max_trees], [f.classes_]) for l, f in enumerate(model.estimators_)]
        n_labels = len(model.estimators_)
    else:
        n_labels = model.n_outputs_
        groups = [(np.arange(n_labels), model.estimators_[:max_trees], list(model.classes_))]
    nnz = 0
    for labels, estimators, classes in groups:
        positive = [positive_index(c) for c in classes]
        for est in estimators:
            t = est.tree_
            values = np.zeros((t.node_count, n_labels))
            for out, label in enumerate(labels):
                if positive[out] is not None:
                    values[:, label] = t.value[:, out, positive[out]]
            edge = np.full(t.node_count, -1, np.int64)
            for u in np.flatnonzero(t.children_left >= 0):
                j = int(t.feature[u])
                b = int(np.searchsorted(edges[j], float(t.threshold[u])))
                edge[t.children_left[u]] = key_id.setdefault((j, b, 0), len(key_id))
                edge[t.children_right[u]] = key_id.setdefault((j, b, 1), len(key_id))
            leaves, ptr, ids = _paths(t.children_left, t.children_right, edge)
            trees.append(TreeView(t.children_left, t.children_right, t.feature, t.threshold,
                                  t.weighted_n_node_samples.copy(), values, labels, edge, leaves, est))
            rows_ptr.append(ptr[1:] + nnz)
            nnz += len(ids)
            rows_ids.append(ids)
            offset.append(offset[-1] + len(leaves))
    indptr = np.concatenate(rows_ptr)
    ids = np.concatenate(rows_ids)
    M = sp.csr_matrix((np.ones(len(ids), np.float32), ids, indptr), shape=(len(indptr) - 1, len(key_id)))
    length = np.diff(indptr)
    M.sum_duplicates()
    M.data[:] = 1.0
    return Compiled(trees, M, np.array(offset), list(key_id), n_labels, length)


# -- gains, activity, masses -------------------------------------------------------------------

@nb.njit(cache=True)
def _credit(left, right, weight, p, edge, out):
    """Directional gains of one label for one tree, the rule of dpg_mtl.gain.directional_gains."""
    for u in range(len(left)):
        l = left[u]
        if l < 0:
            continue
        r = right[u]
        g = (weight[u] * 2 * p[u] * (1 - p[u]) - weight[l] * 2 * p[l] * (1 - p[l])
             - weight[r] * 2 * p[r] * (1 - p[r]))
        if g <= 0:
            continue
        if p[l] == p[r]:
            out[edge[l]] += g / 2
            out[edge[r]] += g / 2
        elif p[l] > p[r]:
            out[edge[l]] += g
        else:
            out[edge[r]] += g


def gains(c: Compiled, values=None):
    G = np.zeros((c.n_labels, len(c.keys)))
    for i, t in enumerate(c.trees):
        v = t.values if values is None else values[i]
        for label in t.labels:
            _credit(t.left, t.right, t.weight, np.ascontiguousarray(v[:, label]), t.edge, G[label])
    return G


def active(G, top=25, minimum=.05):
    out = np.zeros(G.shape, bool)
    for l, g in enumerate(G):
        pos = g[g > 0]
        if len(pos):
            out[l] = (g > 0) & (g >= np.percentile(pos, 100 - top)) & (g >= minimum * pos.max())
    return out


def leaf_mass(c: Compiled, weights=None, values=None):
    """Traces x labels decision mass; weights: per-tree leaf weights, default in-bag."""
    parts = []
    for i, t in enumerate(c.trees):
        v = t.values if values is None else values[i]
        w = t.weight[t.leaves] if weights is None else weights[i]
        parts.append(w[:, None] * v[t.leaves])
    return np.vstack(parts)


def routed_weights(c: Compiled, X):
    """Number of rows of X reaching each leaf, per tree."""
    X = X.astype(np.float32)
    return [np.bincount(t.estimator.apply(X, check_input=False), minlength=len(t.left))[t.leaves].astype(float)
            for t in c.trees]


def matrix_from(values, pairs, n):
    out = np.full((n, n), np.nan)
    for (a, b), v in zip(pairs, values):
        out[a, b] = v
    return out


def _ratio(num, den):
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0)


def flow_measures(c, mass, act, G=None, only_spf=False, hits=None):
    """SPF, intensity and trace coverage for all ordered pairs, as label x label matrices."""
    n = c.n_labels
    unordered = list(combinations(range(n), 2))
    if hits is None:
        hits = shared_hits(c, act)
    total = mass.sum(0)
    names = ("spf",) if only_spf else ("spf", "spi", "spi_g", "tcov")
    out = {k: np.full((n, n), np.nan) for k in names}
    if not only_spf:
        n_act = c.M @ act.T.astype(np.float32)
        g_act = c.M @ (act * G).T
        positive = (mass > 0)
    for k, (a, b) in enumerate(unordered):
        covered = hits[:, k] > 0
        for s, t in ((a, b), (b, a)):
            m = mass[:, t]
            out["spf"][s, t] = m[covered].sum() / total[t] if total[t] > 0 else 0.0
            if only_spf:
                continue
            out["spi"][s, t] = (m * _ratio(hits[:, k].astype(float), n_act[:, t])).sum() / total[t] if total[t] > 0 else 0.0
            shared_gain = c.M @ ((act[a] & act[b]) * G[t])
            out["spi_g"][s, t] = (m * _ratio(shared_gain, g_act[:, t])).sum() / total[t] if total[t] > 0 else 0.0
            out["tcov"][s, t] = covered[positive[:, t]].mean() if positive[:, t].any() else 0.0
    return out


def shared_hits(c, act):
    pairs = list(combinations(range(c.n_labels), 2))
    shared = np.stack([act[a] & act[b] for a, b in pairs], 1).astype(np.float32)
    return c.M @ shared


def overlap_measures(c, G, act):
    n = c.n_labels
    names = ("jac", "wjac", "cos", "cont", "gwo", "mdi")
    out = {k: np.full((n, n), np.nan) for k in names}
    total = G.sum(1, keepdims=True)
    N = np.divide(G, total, out=np.zeros_like(G), where=total > 0)
    features = np.array([k[0] for k in c.keys])
    F = np.stack([np.bincount(features, weights=g, minlength=features.max() + 1) for g in N])

    def cosine(x, y):
        d = np.linalg.norm(x) * np.linalg.norm(y)
        return float(x @ y / d) if d else 0.0

    for a, b in permutations(range(n), 2):
        C = act[a] & act[b]
        union = (act[a] | act[b]).sum()
        top = np.maximum(N[a], N[b]).sum()
        out["jac"][a, b] = C.sum() / union if union else 0.0
        out["wjac"][a, b] = np.minimum(N[a], N[b]).sum() / top if top else 0.0
        out["cos"][a, b] = cosine(G[a], G[b])
        out["cont"][a, b] = C.sum() / act[b].sum() if act[b].any() else 0.0
        out["gwo"][a, b] = G[b][C].sum() / G[b][act[b]].sum() if act[b].any() else 0.0
        out["mdi"][a, b] = cosine(F[a], F[b])
    return out


# -- knock-out ---------------------------------------------------------------------------------

@nb.njit(cache=True)
def _knock(left, right, feature, threshold, weight, values, knocked, X, labels, out):
    stack = np.empty(len(left) + 1, np.int64)
    share = np.empty(len(left) + 1, np.float64)
    for i in range(X.shape[0]):
        top = 0
        stack[0] = 0
        share[0] = 1.0
        while top >= 0:
            u = stack[top]
            s = share[top]
            top -= 1
            if left[u] < 0:
                for l in labels:
                    out[i, l] += s * values[u, l]
            elif knocked[u]:
                top += 1
                stack[top] = left[u]
                share[top] = s * weight[left[u]] / weight[u]
                top += 1
                stack[top] = right[u]
                share[top] = s * weight[right[u]] / weight[u]
            else:
                top += 1
                stack[top] = left[u] if X[i, feature[u]] <= threshold[u] else right[u]
                share[top] = s


def predict_knocked(c, X, mask, labels=None):
    """Forest probabilities with every split that produces a predicate of `mask` neutralized."""
    X = X.astype(np.float32)
    out = np.zeros((len(X), c.n_labels))
    trees = np.zeros(c.n_labels)
    wanted = np.arange(c.n_labels) if labels is None else np.asarray(labels)
    for t in c.trees:
        use = np.intersect1d(t.labels, wanted)
        if not len(use):
            continue
        knocked = np.zeros(len(t.left), bool)
        inner = np.flatnonzero(t.left >= 0)
        knocked[inner] = mask[t.edge[t.left[inner]]] | mask[t.edge[t.right[inner]]]
        _knock(t.left, t.right, t.feature, t.threshold, t.weight, t.values, knocked, X, use, out)
        trees[use] += 1
    return out / np.maximum(trees, 1)


def knockout(c, X, act):
    n = c.n_labels
    base = predict_knocked(c, X, np.zeros(len(c.keys), bool))
    own = np.stack([np.abs(predict_knocked(c, X, act[a]) - base).mean(0) for a in range(n)])   # own[A, B] = D_B(A_A)
    ko, koc = np.full((n, n), np.nan), np.full((n, n), np.nan)
    for a, b in combinations(range(n), 2):
        shared = np.abs(predict_knocked(c, X, act[a] & act[b], (a, b)) - base).mean(0)
        for s, t in ((a, b), (b, a)):
            d = own[t, t]
            ko[s, t] = own[s, t] / d if d > 0 else 0.0
            koc[s, t] = shared[t] / d if d > 0 else 0.0
    return {"ko": ko, "ko_c": koc}


# -- fixed-structure null ----------------------------------------------------------------------

@nb.njit(cache=True)
def _up(left, right, counts):
    for u in range(len(left) - 1, -1, -1):
        if left[u] >= 0:
            counts[u] = counts[left[u]] + counts[right[u]]


def inbag_tables(c, X):
    """Leaf of every training instance and its bootstrap count, per tree."""
    X = X.astype(np.float32)
    n = len(X)
    return [(t.estimator.apply(X, check_input=False),
             np.bincount(_generate_sample_indices(t.estimator.random_state, n, n), minlength=n).astype(float))
            for t in c.trees]


def refill(c, tables, Y):
    """Node class fractions when the labels Y are sent through the fixed trees."""
    out = []
    for t, (leaf, count) in zip(c.trees, tables):
        v = np.zeros((len(t.left), c.n_labels))
        for label in t.labels:
            positives = np.bincount(leaf, weights=count * Y[:, label], minlength=len(t.left))
            _up(t.left, t.right, positives)
            v[:, label] = positives / t.weight
        out.append(v)
    return out


def fixed_structure_null(c, X, Y, n_permutations, rng):
    tables = inbag_tables(c, X)
    check = max(float(np.abs(a - t.values).max()) for a, t in zip(refill(c, tables, Y), c.trees))
    draws = []
    for _ in range(n_permutations):
        v = refill(c, tables, Y[rng.permutation(len(Y))])
        draws.append(flow_measures(c, leaf_mass(c, values=v), active(gains(c, v)), only_spf=True)["spf"])
    return np.stack(draws), check


# -- lifts -------------------------------------------------------------------------------------

def lift_classes(c, act, weights=None, X=None, Y=None):
    """Lift matrix (labels x predicates) from in-bag, routed or observed-label masses; NaN without mass."""
    if Y is None:
        mass = leaf_mass(c, weights)
        w = np.concatenate([t.weight[t.leaves] if weights is None else weights[i] for i, t in enumerate(c.trees)])
    else:
        X = X.astype(np.float32)
        parts, ws = [], []
        for t in c.trees:
            leaf = t.estimator.apply(X, check_input=False)
            parts.append(np.stack([np.bincount(leaf, weights=Y[:, l], minlength=len(t.left))[t.leaves]
                                   for l in range(Y.shape[1])], 1))
            ws.append(np.bincount(leaf, minlength=len(t.left))[t.leaves].astype(float))
        mass, w = np.vstack(parts), np.concatenate(ws)
    used = np.flatnonzero(act.any(0))
    S = c.M[:, used]
    W = S.T @ w
    F = S.T @ mass
    rate = mass.sum(0) / w.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = (F / W[:, None]) / rate
    return used, lift, W
