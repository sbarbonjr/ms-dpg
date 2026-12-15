"""Fitting and extraction of multi-sink Decision Predicate Graphs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise, permutations
from typing import Any

import networkx as nx
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.tree import _tree

from .gain import directional_gains, positive_index
from .measures import active_predicates, gain_overlap, jaccard, set_containment
from .predicates import Predicate, predicate_key, quantile_edges


@dataclass(frozen=True)
class Trace:
    tree: Any
    predicates: tuple[Predicate, ...]
    weight: float
    probabilities: np.ndarray
    leaf: int = -1


def sink(label: int) -> tuple[str, int]:
    return ("sink", label)


def _share(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.where(denominator > 0, numerator / denominator, 0.0)
    np.fill_diagonal(result, np.nan)
    return result


@dataclass
class _Graph:
    n_labels: int
    matching: str
    weighting: str
    graph: nx.DiGraph = field(default_factory=nx.DiGraph)
    traces: list[Trace] = field(default_factory=list)
    gains: list[dict[Predicate, float]] = field(default_factory=list)
    is_br: bool = False
    threshold_sum: defaultdict = field(default_factory=lambda: defaultdict(float))
    threshold_count: defaultdict = field(default_factory=lambda: defaultdict(int))
    estimators: dict = field(default_factory=dict)

    def _bump_edge(self, source: Any, target: Any, weight: float) -> None:
        if self.graph.has_edge(source, target):
            self.graph[source][target]["weight"] += weight
        else:
            self.graph.add_edge(source, target, weight=weight)

    def _add_tree(
        self,
        tree_id: Any,
        estimator: Any,
        label_columns: list[int],
        classes_per_label: list[np.ndarray],
        X: np.ndarray,
        edges: list[np.ndarray] | None,
    ) -> None:
        tree = estimator.tree_
        self.estimators[tree_id] = estimator
        weights = (
            tree.weighted_n_node_samples
            if self.weighting == "inbag"
            else np.bincount(estimator.apply(X), minlength=tree.node_count).astype(
                float
            )
        )
        positives = [positive_index(classes) for classes in classes_per_label]

        def walk(node: int, path: tuple[Predicate, ...]) -> None:
            left = int(tree.children_left[node])
            if left == _tree.TREE_LEAF:
                weight = float(weights[node])
                if weight <= 0:
                    return
                probabilities = np.full(self.n_labels, np.nan)
                for output, label in enumerate(label_columns):
                    pos = positives[output]
                    probabilities[label] = (
                        0.0 if pos is None else float(tree.value[node, output, pos])
                    )
                trace = Trace(tree_id, path, weight, probabilities, node)
                self.traces.append(trace)
                for a, b in pairwise(path):
                    self._bump_edge(a, b, weight)
                if path:
                    for label in label_columns:
                        self._bump_edge(
                            path[-1], sink(label), weight * probabilities[label]
                        )
                return
            right = int(tree.children_right[node])
            feature, threshold = int(tree.feature[node]), float(tree.threshold[node])
            left_key = predicate_key(feature, threshold, "<=", self.matching, edges)
            right_key = predicate_key(feature, threshold, ">", self.matching, edges)
            # Matching can merge distinct raw thresholds into one key. Retain
            # their mean for readable predicate text without changing keys.
            for key in (left_key, right_key):
                self.threshold_sum[key] += threshold
                self.threshold_count[key] += 1
            walk(left, (*path, left_key))
            walk(right, (*path, right_key))

        walk(0, ())

    def finish(self) -> None:
        self.gains = [dict(gain) for gain in self.gains]
        self.thresholds = {
            key: self.threshold_sum[key] / self.threshold_count[key]
            for key in self.threshold_sum
        }
        for label in range(self.n_labels):
            self.graph.add_node(sink(label), kind="sink")
        for node in self.graph.nodes:
            if node[0] != "sink":
                self.graph.nodes[node]["kind"] = "predicate"

    def records(self) -> tuple[list[dict], np.ndarray, list[dict]]:
        masses = np.zeros(self.n_labels)
        predicate_mass = [defaultdict(float) for _ in range(self.n_labels)]
        records: list[dict] = []
        for trace in self.traces:
            for label, probability in enumerate(trace.probabilities):
                if np.isnan(probability):
                    continue
                mass = trace.weight * probability
                masses[label] += mass
                for predicate in trace.predicates:
                    predicate_mass[label][predicate] += mass
                records.append(
                    {
                        "tree": trace.tree,
                        "label": label,
                        "mass": mass,
                        "predicates": trace.predicates,
                    }
                )
        return records, masses, [dict(item) for item in predicate_mass]

    def node_flow(self) -> tuple[dict, dict]:
        weight: defaultdict = defaultdict(float)
        flow: defaultdict = defaultdict(lambda: np.zeros(self.n_labels))
        for trace in self.traces:
            probabilities = np.nan_to_num(trace.probabilities)
            for predicate in set(trace.predicates):
                weight[predicate] += trace.weight
                flow[predicate] += trace.weight * probabilities
        return dict(weight), dict(flow)

    def trace_weights(self, X: np.ndarray | None = None) -> np.ndarray:
        """Return in-bag trace weights, or the number of rows of X on each trace."""
        if X is None:
            return np.array([trace.weight for trace in self.traces])
        counts = {
            tree_id: np.bincount(
                estimator.apply(X), minlength=estimator.tree_.node_count
            )
            for tree_id, estimator in self.estimators.items()
        }
        return np.array(
            [counts[trace.tree][trace.leaf] for trace in self.traces], dtype=float
        )

    def active_sets(self, top_percent: float, minimum_fraction: float) -> list[set]:
        return [
            active_predicates(gains, top_percent, minimum_fraction)
            for gains in self.gains
        ]

    def spi_matrix(
        self,
        top_percent: float,
        minimum_fraction: float,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        n = self.n_labels
        active = self.active_sets(top_percent, minimum_fraction)
        weights = self.trace_weights() if weights is None else weights
        numerator, denominator = np.zeros((n, n)), np.zeros(n)
        for trace, weight in zip(self.traces, weights, strict=True):
            masses = weight * np.nan_to_num(trace.probabilities)
            denominator += masses
            own = [active[label].intersection(trace.predicates) for label in range(n)]
            for target in range(n):
                if not own[target] or masses[target] == 0:
                    continue
                for source in range(n):
                    shared = len(own[target] & active[source])
                    numerator[source, target] += (
                        masses[target] * shared / len(own[target])
                    )
        return _share(numerator, denominator)

    def spf_matrix(
        self,
        top_percent: float,
        minimum_fraction: float,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        n = self.n_labels
        weights = self.trace_weights() if weights is None else weights
        bits: defaultdict = defaultdict(int)
        for label, gains in enumerate(self.gains):
            for predicate in active_predicates(gains, top_percent, minimum_fraction):
                bits[predicate] |= 1 << label
        numerator, denominator = np.zeros((n, n)), np.zeros(n)
        for trace, weight in zip(self.traces, weights, strict=True):
            masses = weight * np.nan_to_num(trace.probabilities)
            denominator += masses
            reach = [0] * n
            for predicate in set(trace.predicates):
                mask = bits.get(predicate, 0)
                for source in range(n):
                    if mask >> source & 1:
                        reach[source] |= mask
            for source, mask in enumerate(reach):
                for target in range(n):
                    if mask >> target & 1:
                        numerator[source, target] += masses[target]
        return _share(numerator, denominator)

    def lifts(self) -> dict[Predicate, np.ndarray]:
        if self.is_br:
            raise NotImplementedError(
                "lifts are defined for native multi-output forests only"
            )
        weight, flow = self.node_flow()
        total_weight = sum(trace.weight for trace in self.traces)
        baseline = (
            sum(trace.weight * trace.probabilities for trace in self.traces)
            / total_weight
        )
        return {key: (flow[key] / weight[key]) / baseline for key in weight}


class MSDPG:
    """Explain a fitted multi-output random forest with a multi-sink DPG.

    Parameters
    ----------
    matching : {"quantile", "exact"}, default="quantile"
        Predicate matching rule. Quantile matching maps thresholds into bins.
    bins : int, default=32
        Number of feature-wise training quantile bins.
    top_percent, minimum_fraction : float
        Active-predicate gain cutoffs used by Shared Predicate Flow.
    """

    def __init__(
        self,
        matching: str = "quantile",
        bins: int = 32,
        top_percent: float = 25,
        minimum_fraction: float = 0.05,
        weighting: str = "inbag",
    ) -> None:
        if matching not in {"quantile", "exact"}:
            raise ValueError("matching must be 'quantile' or 'exact'")
        if weighting not in {"inbag", "train"}:
            raise ValueError("weighting must be 'inbag' or 'train'")
        self.matching, self.bins = matching, bins
        self.top_percent, self.minimum_fraction, self.weighting = (
            top_percent,
            minimum_fraction,
            weighting,
        )

    def fit(
        self,
        forest: Any,
        X: np.ndarray,
        label_names: list[str] | None = None,
        feature_names: list[str] | None = None,
    ) -> MSDPG:
        """Extract traces, sinks, and gains from a fitted supported forest."""
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional training matrix")
        edges = quantile_edges(X, self.bins) if self.matching == "quantile" else None
        if isinstance(forest, RandomForestClassifier):
            if getattr(forest, "n_outputs_", 1) < 2:
                raise ValueError("single-output forests should be explained with DPG")
            classes = list(forest.classes_)
            if any(not set(np.asarray(item)).issubset({0, 1}) for item in classes):
                raise ValueError("ms-DPG supports binary labels only")
            graph = _Graph(
                len(classes),
                self.matching,
                self.weighting,
                gains=[defaultdict(float) for _ in classes],
            )
            for tree_id, estimator in enumerate(forest.estimators_):
                for label, class_values in enumerate(classes):
                    for key, value in directional_gains(
                        estimator, label, class_values, self.matching, edges
                    ).items():
                        graph.gains[label][key] += value
                graph._add_tree(
                    tree_id, estimator, list(range(len(classes))), classes, X, edges
                )
            is_br = False
        elif isinstance(forest, MultiOutputClassifier):
            estimators = forest.estimators_
            if len(estimators) < 2 or not all(
                isinstance(item, RandomForestClassifier) for item in estimators
            ):
                raise ValueError(
                    "BR requires a MultiOutputClassifier of "
                    "RandomForestClassifier estimators"
                )
            classes = [item.classes_ for item in estimators]
            if any(not set(np.asarray(item)).issubset({0, 1}) for item in classes):
                raise ValueError("ms-DPG supports binary labels only")
            graph = _Graph(
                len(estimators),
                self.matching,
                self.weighting,
                gains=[defaultdict(float) for _ in estimators],
                is_br=True,
            )
            for label, rf in enumerate(estimators):
                for tree_id, estimator in enumerate(rf.estimators_):
                    for key, value in directional_gains(
                        estimator, 0, rf.classes_, self.matching, edges
                    ).items():
                        graph.gains[label][key] += value
                    graph._add_tree(
                        (label, tree_id), estimator, [label], [rf.classes_], X, edges
                    )
            is_br = True
        else:
            raise TypeError(
                "forest must be RandomForestClassifier or "
                "MultiOutputClassifier of random forests"
            )
        graph.finish()
        self._graph, self.forest_, self.is_br_ = graph, forest, is_br
        # Expose the extracted representation for structural analyses while
        # keeping construction internals private.
        self.graph, self.traces, self.gains = graph.graph, graph.traces, graph.gains
        self.predicate_thresholds_ = graph.thresholds
        self.label_names_ = (
            list(label_names)
            if label_names is not None
            else [str(i) for i in range(graph.n_labels)]
        )
        if len(self.label_names_) != graph.n_labels:
            raise ValueError("label_names length must equal the number of labels")
        self.feature_names_ = (
            list(feature_names)
            if feature_names is not None
            else [f"x{j}" for j in range(X.shape[1])]
        )
        if len(self.feature_names_) != X.shape[1]:
            raise ValueError("feature_names length must equal X.shape[1]")
        return self

    def _require_fit(self) -> None:
        if not hasattr(self, "_graph"):
            raise ValueError("call fit before querying an ms-DPG")

    def _weights(self, X: np.ndarray | None) -> np.ndarray:
        self._require_fit()
        if X is None:
            return self._graph.trace_weights()
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != len(self.feature_names_):
            raise ValueError("X must have the same features as the training matrix")
        return self._graph.trace_weights(X)

    def spf_matrix(self, X: np.ndarray | None = None) -> np.ndarray:
        """Return SPF(A→B) for all ordered label pairs; the diagonal is NaN.

        By default the traces carry their in-bag mass. With ``X``, they carry the
        mass of the rows of ``X`` that reach them, e.g. of held-out inputs. The trees,
        their probabilities and the active predicates stay fixed; no labels are needed.
        """
        weights = self._weights(X)
        return self._graph.spf_matrix(self.top_percent, self.minimum_fraction, weights)

    def spi_matrix(self, X: np.ndarray | None = None) -> np.ndarray:
        """Return Shared Predicate Intensity for all ordered label pairs.

        SPF counts a trace in full once it contains one shared active predicate. SPI
        counts it by the share of its predicates active for B that are also active for
        A, so ``SPI <= SPF``. ``X`` has the same meaning as in :meth:`spf_matrix`.
        """
        weights = self._weights(X)
        return self._graph.spi_matrix(self.top_percent, self.minimum_fraction, weights)

    def overlap_matrix(self, kind: str = "gain") -> np.ndarray:
        """Return the overlap of the active predicate sets, without using traces.

        ``kind`` is ``"gain"`` (share of the gain of B's active predicates that are
        active for A), ``"containment"`` (share of their number) or ``"jaccard"``
        (symmetric).
        """
        self._require_fit()
        functions = {
            "gain": lambda a, b, gains: gain_overlap(a, b, gains),
            "containment": lambda a, b, gains: set_containment(a, b),
            "jaccard": lambda a, b, gains: jaccard(a, b),
        }
        if kind not in functions:
            raise ValueError("kind must be 'gain', 'containment' or 'jaccard'")
        active = self._graph.active_sets(self.top_percent, self.minimum_fraction)
        result = np.full((len(active), len(active)), np.nan)
        for a, b in permutations(range(len(active)), 2):
            result[a, b] = functions[kind](active[a], active[b], self._graph.gains[b])
        return result

    def node_flow(self) -> tuple[dict, dict]:
        """Return predicate trace mass and per-label decision flow."""
        self._require_fit()
        return self._graph.node_flow()

    def lift(self) -> dict[Predicate, np.ndarray]:
        """Return native-forest predicate lifts ``(F_l(v)/W(v))/pi_l``."""
        self._require_fit()
        return self._graph.lifts()

    def extraction(self) -> tuple[list[dict], np.ndarray, list[dict]]:
        """Return legacy path records, label sink masses, and predicate masses."""
        self._require_fit()
        return self._graph.records()

    def explain(self):
        """Return the global SPF and pair-level explanation interface."""
        self._require_fit()
        from .explanation import Explanation

        return Explanation(self)
