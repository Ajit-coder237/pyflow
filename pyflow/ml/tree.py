"""Pure-Python CART decision tree used by PyFlow's Random Forest."""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any


@dataclass
class TreeNode:
    prediction: Any
    feature_index: int | None = None
    threshold: float | None = None
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None


def _gini(counts: Counter, total: int) -> float:
    if total <= 0:
        return 0.0
    return 1.0 - sum((count / total) ** 2 for count in counts.values())


def _majority(labels: list[Any]) -> Any:
    counts = Counter(labels)
    return min(counts, key=lambda label: (-counts[label], repr(label)))


class DecisionTreeClassifier:
    """Binary-split CART classifier for finite numeric features."""

    def __init__(
        self,
        max_depth: int | None = 8,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: str | int | float | None = "sqrt",
    ):
        if max_depth is not None and (
            isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1
        ):
            raise ValueError("max_depth must be an integer >= 1 or None")
        if isinstance(min_samples_split, bool) or not isinstance(min_samples_split, int) or min_samples_split < 2:
            raise ValueError("min_samples_split must be an integer >= 2")
        if isinstance(min_samples_leaf, bool) or not isinstance(min_samples_leaf, int) or min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be an integer >= 1")
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.root_: TreeNode | None = None
        self.n_features_in_: int = 0
        self.feature_importances_: list[float] = []

    def _feature_count(self, n_features: int) -> int:
        value = self.max_features
        if value is None:
            return n_features
        if value == "sqrt":
            return max(1, int(math.sqrt(n_features)))
        if value == "log2":
            return max(1, int(math.log2(max(2, n_features))))
        if isinstance(value, bool):
            raise ValueError("max_features must not be bool")
        if isinstance(value, int):
            if value < 1:
                raise ValueError("integer max_features must be >= 1")
            return min(n_features, value)
        if isinstance(value, float):
            if not 0.0 < value <= 1.0:
                raise ValueError("float max_features must be in (0, 1]")
            return max(1, min(n_features, int(math.ceil(value * n_features))))
        raise ValueError("max_features must be None, 'sqrt', 'log2', int, or float")

    def fit(self, X: list[list[float]], y: list[Any], seed: int = 0):
        if not X or len(X) != len(y):
            raise ValueError("X and y must contain the same non-zero number of rows")
        n_features = len(X[0])
        if n_features == 0 or any(len(row) != n_features for row in X):
            raise ValueError("X must be a rectangular matrix with at least one feature")
        for row_index, row in enumerate(X):
            for feature_index, value in enumerate(row):
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(
                        f"X[{row_index}][{feature_index}] must be a finite numeric value"
                    )
        self.n_features_in_ = n_features
        self.feature_importances_ = [0.0] * n_features
        rng = random.Random(seed)
        indices = list(range(len(y)))
        self.root_ = self._build(X, y, indices, 0, rng)
        total = sum(self.feature_importances_)
        if total > 0:
            self.feature_importances_ = [value / total for value in self.feature_importances_]
        return self

    def _best_split(self, X, y, indices, rng):
        n_samples = len(indices)
        n_features = self.n_features_in_
        feature_count = self._feature_count(n_features)
        features = sorted(rng.sample(range(n_features), feature_count))
        parent_counts = Counter(y[index] for index in indices)
        parent_impurity = _gini(parent_counts, n_samples)
        best = None
        best_gain = 0.0

        for feature in features:
            ordered = sorted(
                ((X[index][feature], y[index]) for index in indices),
                key=lambda item: item[0],
            )
            left_counts = Counter()
            right_counts = parent_counts.copy()
            for split_at in range(n_samples - 1):
                value, label = ordered[split_at]
                left_counts[label] += 1
                right_counts[label] -= 1
                if right_counts[label] == 0:
                    del right_counts[label]
                left_n = split_at + 1
                right_n = n_samples - left_n
                next_value = ordered[split_at + 1][0]
                if (
                    left_n < self.min_samples_leaf
                    or right_n < self.min_samples_leaf
                    or value == next_value
                ):
                    continue
                weighted = (
                    left_n * _gini(left_counts, left_n)
                    + right_n * _gini(right_counts, right_n)
                ) / n_samples
                gain = parent_impurity - weighted
                threshold = value / 2.0 + next_value / 2.0
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best = (feature, threshold, gain)
        return best

    def _build(self, X, y, indices, depth, rng) -> TreeNode:
        labels = [y[index] for index in indices]
        prediction = _majority(labels)
        node = TreeNode(prediction=prediction)
        pure = len(set(labels)) == 1
        depth_limited = self.max_depth is not None and depth >= self.max_depth
        if pure or depth_limited or len(indices) < self.min_samples_split:
            return node

        split = self._best_split(X, y, indices, rng)
        if split is None:
            return node
        feature, threshold, gain = split
        left_indices = [i for i in indices if X[i][feature] <= threshold]
        right_indices = [i for i in indices if X[i][feature] > threshold]
        if not left_indices or not right_indices:
            return node

        self.feature_importances_[feature] += gain * len(indices)
        node.feature_index = feature
        node.threshold = threshold
        node.left = self._build(X, y, left_indices, depth + 1, rng)
        node.right = self._build(X, y, right_indices, depth + 1, rng)
        return node

    @staticmethod
    def _predict_one(node: TreeNode, row: list[float]):
        while node.feature_index is not None:
            if row[node.feature_index] <= node.threshold:
                node = node.left
            else:
                node = node.right
            if node is None:
                raise RuntimeError("Decision tree contains an incomplete split node")
        return node.prediction

    def predict(self, X: list[list[float]]) -> list[Any]:
        if self.root_ is None:
            raise RuntimeError("DecisionTreeClassifier must be fitted before predict()")
        if any(len(row) != self.n_features_in_ for row in X):
            raise ValueError(f"Expected {self.n_features_in_} features per row")
        return [self._predict_one(self.root_, row) for row in X]
