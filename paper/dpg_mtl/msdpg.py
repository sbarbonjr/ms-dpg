"""Multi-sink Decision Predicate Graph (ms-DPG) as an explicit data structure.

The graph follows the DPG construction: nodes are directional predicates merged
across trees by a matching key, edges are the transitions executed between
consecutive predicates, and every leaf feeds one sink per label with
fractional mass w_r * p_{r,l}.  A trace index keeps, for every executed
root-to-leaf path, its predicates, leaf weight and per-label probabilities, so
that path-level quantities such as SPF stay exact after aggregation.

Two leaf weightings are supported:

* ``"inbag"``  w_r = weighted_n_node_samples[leaf], the bootstrap in-bag mass
  stored in the fitted tree (the registered definition of sink mass);
* ``"train"``  w_r = number of training instances reaching the leaf when the
  training set is propagated through the tree, which is the execution-trace
  semantics of the DPG library.

``MSDPG.extraction()`` returns the same ``SinkExtraction`` object as
``dpg_mtl.sinks``, so ``dpg_mtl.metrics.tc`` and the existing experiments can
consume it unchanged.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from sklearn.tree import _tree

from .gain import directional_gains, positive_index
from .predicates import Predicate, predicate_key
from .sinks import SinkExtraction

WEIGHTINGS = ("inbag", "train")


def sink(label: int) -> tuple[str, int]:
    return ("sink", label)


@dataclass
class Trace:
    tree: object                    # tree index, or (label, tree index) for BR forests
    predicates: tuple[Predicate, ...]
    weight: float                   # w_r
    probabilities: np.ndarray       # p_{r,l}; NaN for labels the tree does not predict


@dataclass
class MSDPG:
    n_labels: int
    weighting: str
    mode: str
    graph: nx.DiGraph = field(default_factory=nx.DiGraph)
    traces: list[Trace] = field(default_factory=list)
    gains: list[dict] = field(default_factory=list)

    # -- construction ---------------------------------------------------------------
    def _add_tree(self, tree_id, estimator, label_columns, classes_per_label, X, edges):
        tree = estimator.tree_
        if self.weighting == "inbag":
            weights = tree.weighted_n_node_samples
        else:
            weights = np.bincount(estimator.apply(X), minlength=tree.node_count).astype(float)
        positives = [positive_index(c) for c in classes_per_label]

        def walk(node, path):
            left = int(tree.children_left[node])
            if left == _tree.TREE_LEAF:
                w = float(weights[node])
                if w <= 0:
                    return
                p = np.full(self.n_labels, np.nan)
                for out, label in enumerate(label_columns):
                    pos = positives[out]
                    p[label] = 0.0 if pos is None else float(tree.value[node, out, pos])
                self.traces.append(Trace(tree_id, path, w, p))
                for a, b in zip(path, path[1:]):
                    self._bump_edge(a, b, w)
                if path:
                    for label in label_columns:
                        self._bump_edge(path[-1], sink(label), w * p[label])
                return
            right = int(tree.children_right[node])
            feature, threshold = int(tree.feature[node]), float(tree.threshold[node])
            walk(left, path + (predicate_key(feature, threshold, "<=", self.mode, edges),))
            walk(right, path + (predicate_key(feature, threshold, ">", self.mode, edges),))

        walk(0, tuple())

    def _bump_edge(self, a, b, w):
        if self.graph.has_edge(a, b):
            self.graph[a][b]["weight"] += w
        else:
            self.graph.add_edge(a, b, weight=w)

    @classmethod
    def from_native(cls, model, X=None, mode="q32", edges=None, weighting="inbag"):
        if weighting not in WEIGHTINGS or (weighting == "train" and X is None):
            raise ValueError("weighting must be 'inbag', or 'train' with the training matrix X")
        # scikit-learn stores one class array per output, except for single-output forests.
        classes = list(model.classes_) if model.n_outputs_ > 1 else [model.classes_]
        n_labels = len(classes)
        g = cls(n_labels, weighting, mode)
        g.gains = [defaultdict(float) for _ in range(n_labels)]
        for t, est in enumerate(model.estimators_):
            for label in range(n_labels):
                for key, value in directional_gains(est, label, classes[label], mode, edges).items():
                    g.gains[label][key] += value
            g._add_tree(t, est, list(range(n_labels)), classes, X, edges)
        g._finish()
        return g

    @classmethod
    def from_binary_relevance(cls, model, X=None, mode="q32", edges=None, weighting="inbag"):
        """Merge the per-label forests of a BR model into one ms-DPG; each forest feeds its own sink."""
        if weighting not in WEIGHTINGS or (weighting == "train" and X is None):
            raise ValueError("weighting must be 'inbag', or 'train' with the training matrix X")
        n_labels = len(model.estimators_)
        g = cls(n_labels, weighting, mode)
        g.gains = [defaultdict(float) for _ in range(n_labels)]
        for label, forest in enumerate(model.estimators_):
            for t, est in enumerate(forest.estimators_):
                for key, value in directional_gains(est, 0, forest.classes_, mode, edges).items():
                    g.gains[label][key] += value
                g._add_tree((label, t), est, [label], [forest.classes_], X, edges)
        g._finish()
        return g

    def _finish(self):
        self.gains = [dict(x) for x in self.gains]
        for label in range(self.n_labels):
            self.graph.add_node(sink(label), kind="sink")
        for node in self.graph.nodes:
            if node[0] != "sink":
                self.graph.nodes[node]["kind"] = "predicate"

    # -- queries --------------------------------------------------------------------
    def predicate_nodes(self):
        return [n for n, d in self.graph.nodes(data=True) if d.get("kind") == "predicate"]

    def extraction(self) -> SinkExtraction:
        """Path records and masses in the format of ``dpg_mtl.sinks`` (one record per trace and label)."""
        sink_mass = np.zeros(self.n_labels)
        predicate_mass = [defaultdict(float) for _ in range(self.n_labels)]
        records = []
        for tr in self.traces:
            for label in range(self.n_labels):
                p = tr.probabilities[label]
                if np.isnan(p):
                    continue
                mass = tr.weight * p
                sink_mass[label] += mass
                for key in tr.predicates:
                    predicate_mass[label][key] += mass
                records.append({"tree": tr.tree, "label": label, "mass": mass, "predicates": tr.predicates})
        return SinkExtraction(records, sink_mass, [dict(x) for x in predicate_mass], self.gains)

    def node_flow(self):
        """W(v) and F_l(v): trace mass through each predicate node, counted once per trace."""
        weight = defaultdict(float)
        flow = defaultdict(lambda: np.zeros(self.n_labels))
        for tr in self.traces:
            p = np.nan_to_num(tr.probabilities)
            for key in set(tr.predicates):
                weight[key] += tr.weight
                flow[key] += tr.weight * p
        return dict(weight), dict(flow)

    def spf_matrix(self, top_percent: float = 25, minimum_fraction: float = .05) -> np.ndarray:
        """SPF(A -> B) for all ordered pairs in one pass over the traces.

        Equivalent to calling ``dpg_mtl.metrics.tc`` for every pair, but the active sets are
        computed once and each trace is visited once: every predicate carries the bitmask of
        labels for which it is active, and a trace contributes its B-mass to (A, B) when one of
        its predicates is active for both A and B.  Cost O(S*L + R*L^2) instead of
        O(L^3*R + L^2*S) for the per-pair loop (S: total trace length, R: number of traces).
        """
        from .metrics import active_predicates
        n = self.n_labels
        bits: dict = defaultdict(int)
        for label, gains in enumerate(self.gains):
            for key in active_predicates(gains, top_percent, minimum_fraction):
                bits[key] |= 1 << label
        numerator = np.zeros((n, n))
        denominator = np.zeros(n)
        for tr in self.traces:
            valid = ~np.isnan(tr.probabilities)
            mass = np.where(valid, tr.weight * np.nan_to_num(tr.probabilities), 0.0)
            denominator += mass
            reach = [0] * n                       # reach[A]: labels B sharing an active predicate with A
            for key in set(tr.predicates):
                b = bits.get(key, 0)
                if b:
                    for a in range(n):
                        if b >> a & 1:
                            reach[a] |= b
            for a in range(n):
                if reach[a]:
                    targets = [t for t in range(n) if reach[a] >> t & 1]
                    numerator[a, targets] += mass[targets]
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(denominator > 0, numerator / denominator, 0.0)
        np.fill_diagonal(out, np.nan)
        return out

    def lift(self):
        """Eq. (lift): positive rate among the mass through v relative to the forest-wide rate.

        Defined for native forests, where every trace carries a probability for every label.
        """
        if any(np.isnan(tr.probabilities).any() for tr in self.traces):
            raise NotImplementedError("lift is defined for native multi-output forests")
        weight, flow = self.node_flow()
        total_w = sum(tr.weight for tr in self.traces)
        base = sum(tr.weight * np.nan_to_num(tr.probabilities) for tr in self.traces) / total_w
        return {k: (flow[k] / weight[k]) / base for k in weight}
