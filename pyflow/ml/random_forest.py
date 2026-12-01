"""Distributed, tree-parallel Random Forest classification for PyFlow."""

from __future__ import annotations

import copy
import math
import os
import random
from collections import Counter
from typing import Any, Iterable, Mapping

from ..config import PyFlowConfig
from ..scheduler import Task
from .tree import DecisionTreeClassifier


def _validate_test_size(test_size: float) -> None:
    if isinstance(test_size, bool) or not isinstance(test_size, (int, float)):
        raise TypeError("test_size must be a number in [0.0, 1.0)")
    if not math.isfinite(test_size) or not 0.0 <= test_size < 1.0:
        raise ValueError("test_size must be in [0.0, 1.0)")


def _estimate_training_peak_bytes(
    total_rows: int, n_features: int, n_estimators: int,
    max_depth: int | None, workers: int, test_size: float,
) -> int:
    """Conservative, heuristic working-set estimate for driver and active tree workers."""
    training_rows = max(1, int(math.ceil(total_rows * (1.0 - test_size))))
    max_nodes = max(1, 2 * training_rows - 1)
    if max_depth is not None and max_depth < max_nodes.bit_length():
        max_nodes = min(max_nodes, (1 << (max_depth + 1)) - 1)
    node_bytes = max_nodes * 160
    source_records = total_rows * (96 + 32 * n_features)
    feature_matrix = training_rows * (64 + 32 * n_features)
    retained_forest = n_estimators * node_bytes
    active_workers = min(max(1, workers), n_estimators)
    concurrent_workspace = active_workers * (feature_matrix + node_bytes)
    return source_records + feature_matrix + retained_forest + concurrent_workspace


def train_test_split(
    rows: Iterable[Mapping[str, Any]], test_size: float = 0.2, seed: int = 42
) -> tuple[list[dict], list[dict]]:
    """Deterministically shuffle records and return train/test record lists."""
    _validate_test_size(test_size)
    records = [dict(row) for row in rows]
    if len(records) < 2:
        raise ValueError("At least two rows are required for train_test_split")
    test_count = int(round(len(records) * test_size))
    if test_size > 0 and test_count == 0:
        test_count = 1
    if test_count >= len(records):
        test_count = len(records) - 1
    indices = list(range(len(records)))
    random.Random(seed).shuffle(indices)
    test_indices = set(indices[:test_count])
    train = [row for index, row in enumerate(records) if index not in test_indices]
    test = [row for index, row in enumerate(records) if index in test_indices]
    return train, test


def _fit_tree_task(X, y, options, seed):
    """Top-level picklable task function dispatched by PyFlow's scheduler."""
    rng = random.Random(seed)
    if options["bootstrap"]:
        indices = [rng.randrange(len(y)) for _ in range(len(y))]
        sample_X = [X[index] for index in indices]
        sample_y = [y[index] for index in indices]
    else:
        sample_X, sample_y = X, y
    tree = DecisionTreeClassifier(
        max_depth=options["max_depth"],
        min_samples_split=options["min_samples_split"],
        min_samples_leaf=options["min_samples_leaf"],
        max_features=options["max_features"],
    )
    return tree.fit(sample_X, sample_y, seed=seed)


def _feature_matrix(rows, feature_cols):
    matrix = []
    for row_index, row in enumerate(rows):
        values = []
        for column in feature_cols:
            value = row.get(column)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"Feature {column!r} on row {row_index} must be numeric and non-null"
                )
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(
                    f"Feature {column!r} on row {row_index} must be finite"
                )
            values.append(number)
        matrix.append(values)
    return matrix


def _classification_metrics(y_true, y_pred):
    labels = sorted(set(y_true) | set(y_pred), key=repr)
    matrix = [[0 for _ in labels] for _ in labels]
    label_index = {label: index for index, label in enumerate(labels)}
    for actual, predicted in zip(y_true, y_pred):
        matrix[label_index[actual]][label_index[predicted]] += 1

    per_class = []
    for index, label in enumerate(labels):
        true_positive = matrix[index][index]
        false_positive = sum(matrix[row][index] for row in range(len(labels))) - true_positive
        false_negative = sum(matrix[index]) - true_positive
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append((label, precision, recall, f1))

    total = len(y_true)
    correct = sum(matrix[index][index] for index in range(len(labels)))
    return {
        "accuracy": correct / total if total else 0.0,
        "precision_macro": sum(item[1] for item in per_class) / len(per_class) if per_class else 0.0,
        "recall_macro": sum(item[2] for item in per_class) / len(per_class) if per_class else 0.0,
        "f1_macro": sum(item[3] for item in per_class) / len(per_class) if per_class else 0.0,
        "support": total,
        "labels": labels,
        "confusion_matrix": matrix,
        "per_class": {
            str(label): {"precision": precision, "recall": recall, "f1": f1}
            for label, precision, recall, f1 in per_class
        },
    }


class RandomForestClassifier:
    """Train independent CART trees as distributed PyFlow scheduler tasks.

    The initial implementation collects a bounded in-memory training dataset on
    the driver, then parallelizes bootstrap/tree fitting across PyFlow workers.
    It does not yet claim partitioned or out-of-core model training.
    """

    def __init__(
        self,
        n_estimators: int = 20,
        max_depth: int | None = 8,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: str | int | float | None = "sqrt",
        bootstrap: bool = True,
        seed: int = 42,
    ):
        if isinstance(n_estimators, bool) or not isinstance(n_estimators, int) or n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer")
        if max_depth is not None and (
            isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1
        ):
            raise ValueError("max_depth must be an integer >= 1 or None")
        if isinstance(min_samples_split, bool) or not isinstance(min_samples_split, int) or min_samples_split < 2:
            raise ValueError("min_samples_split must be an integer >= 2")
        if isinstance(min_samples_leaf, bool) or not isinstance(min_samples_leaf, int) or min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be an integer >= 1")
        if not isinstance(bootstrap, bool):
            raise TypeError("bootstrap must be a bool")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")
        # Validate max_features before any worker tasks are submitted.
        DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
        )._feature_count(1)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.seed = seed
        self.model_: RandomForestModel | None = None

    def fit(
        self,
        data,
        *,
        label_col: str,
        feature_cols: list[str] | None = None,
        engine=None,
        test_size: float = 0.2,
    ) -> "RandomForestModel":
        if not isinstance(label_col, str) or not label_col:
            raise ValueError("label_col must be a non-empty column name")
        if engine is None:
            from ..executor import Executor

            engine = Executor(
                config=PyFlowConfig(
                    n_workers=max(1, min(4, os.cpu_count() or 1)),
                    use_processes=False,
                )
            )
            owns_engine = True
        else:
            owns_engine = False

        try:
            if isinstance(test_size, bool) or not isinstance(test_size, (int, float)):
                raise TypeError("test_size must be a number in [0.0, 1.0)")
            _validate_test_size(test_size)
            if feature_cols is not None:
                feature_cols = list(feature_cols)
            if (
                engine.config.preflight_enabled
                and hasattr(data, "_plan")
            ):
                from ..preflight import PreflightBlockedError

                report = engine.require_preflight(data._plan)
                model_report = copy.copy(report)
                model_report.blocking_issues = list(report.blocking_issues)
                model_report.warnings = [
                    warning for warning in report.warnings
                    if not warning.startswith("Random Forest training working-set estimate is heuristic")
                ]
                model_report.additional_estimates = dict(report.additional_estimates)
                if feature_cols is not None:
                    from ..executor import schema_of

                    input_schema = schema_of(data._plan, engine._header)
                    if input_schema is None and engine.config.preflight_require_sizing:
                        message = (
                            "Preflight could not statically verify the Random Forest input schema; "
                            "use a schema-preserving DataFrame plan or disable strict sizing."
                        )
                        model_report.blocking_issues.append(message)
                        model_report.warnings.append(message)
                        raise PreflightBlockedError(model_report, [message])
                    if input_schema is not None:
                        missing_columns = [
                            column
                            for column in [label_col, *feature_cols]
                            if column not in input_schema
                        ]
                        if missing_columns:
                            message = (
                                "Random Forest references missing input column(s): "
                                + ", ".join(sorted(set(missing_columns)))
                                + "."
                            )
                            model_report.blocking_issues.append(message)
                            model_report.warnings.append(message)
                            raise PreflightBlockedError(model_report, [message])
                if feature_cols is None:
                    message = (
                        "Explicit feature_cols are required to estimate Random Forest "
                        "training resources before data collection."
                    )
                    if engine.config.preflight_require_sizing:
                        model_report.blocking_issues.append(message)
                        model_report.warnings.append(message)
                        raise PreflightBlockedError(model_report, [message])
                    model_report.warnings.append(message)
                elif report.total_source_rows is None:
                    message = "Preflight could not estimate the source row count for Random Forest training."
                    if engine.config.preflight_require_sizing:
                        model_report.blocking_issues.append(message)
                        model_report.warnings.append(message)
                        raise PreflightBlockedError(model_report, [message])
                    model_report.warnings.append(message)
                else:
                    training_estimate = _estimate_training_peak_bytes(
                        report.total_source_rows,
                        len(feature_cols),
                        self.n_estimators,
                        self.max_depth,
                        engine.config.n_workers,
                        test_size,
                    )
                    model_report.additional_estimates["random_forest_training_peak_bytes"] = (
                        training_estimate
                    )
                    model_report.warnings.append(
                        "Random Forest training working-set estimate is heuristic and includes "
                        "the retained trees plus concurrent worker workspaces."
                    )
                    budget = engine.config.memory_budget_bytes
                    combined_estimate = (report.estimated_peak_bytes or 0) + training_estimate
                    if budget is not None and combined_estimate > 0.85 * budget:
                        message = (
                            "The estimated Random Forest training working set "
                            f"({training_estimate:,} bytes) plus the data-engine peak "
                            f"({(report.estimated_peak_bytes or 0):,} bytes) exceeds "
                            "85% of the configured memory budget."
                        )
                        model_report.blocking_issues.append(message)
                        model_report.warnings.append(message)
                        raise PreflightBlockedError(model_report, [message])
                    engine.last_preflight_report = model_report

            records = data.collect(engine) if hasattr(data, "collect") else [dict(row) for row in data]
            if len(records) < 2:
                raise ValueError("RandomForestClassifier requires at least two records")
            if feature_cols is None:
                feature_cols = [
                    name
                    for name in records[0]
                    if name != label_col
                    and isinstance(records[0].get(name), (int, float))
                    and not isinstance(records[0].get(name), bool)
                ]
            feature_cols = list(feature_cols)
            if (
                not feature_cols
                or any(not isinstance(name, str) or not name for name in feature_cols)
                or len(set(feature_cols)) != len(feature_cols)
                or label_col in feature_cols
            ):
                raise ValueError("feature_cols must contain unique, non-empty names excluding label_col")
            missing = [name for name in [label_col, *feature_cols] if name not in records[0]]
            if missing:
                raise ValueError(f"Missing training column(s): {', '.join(missing)}")
            labels = [row.get(label_col) for row in records]
            if any(label is None for label in labels):
                raise ValueError(f"Label column {label_col!r} contains missing values")
            if any(isinstance(label, float) and not math.isfinite(label) for label in labels):
                raise ValueError(f"Label column {label_col!r} contains non-finite values")
            try:
                set(labels)
            except TypeError as exc:
                raise ValueError(f"Label column {label_col!r} must contain hashable class values") from exc
            _feature_matrix(records, feature_cols)  # validate all rows before dispatching tree tasks

            train_rows, test_rows = train_test_split(records, test_size=test_size, seed=self.seed)
            X_train = _feature_matrix(train_rows, feature_cols)
            y_train = [row[label_col] for row in train_rows]
            y_test = [row[label_col] for row in test_rows]

            options = {
                "max_depth": self.max_depth,
                "min_samples_split": self.min_samples_split,
                "min_samples_leaf": self.min_samples_leaf,
                "max_features": self.max_features,
                "bootstrap": self.bootstrap,
            }
            seed_rng = random.Random(self.seed)
            tasks = [
                Task(
                    id=f"pyflow-rf-tree-{index:04d}",
                    fn=_fit_tree_task,
                    args=(X_train, y_train, options, seed_rng.randrange(0, 2**31)),
                )
                for index in range(self.n_estimators)
            ]
            results = engine.run_tasks(tasks)
            failures = [result for result in results.values() if not result.ok]
            if failures:
                details = "; ".join(f"{item.id}: {item.error}" for item in failures[:3])
                raise RuntimeError(f"Random Forest tree training failed: {details}")
            trees = [results[task.id].value for task in tasks]
            if len(trees) != self.n_estimators:
                raise RuntimeError(
                    f"Expected {self.n_estimators} trained trees, received {len(trees)}"
                )

            model = RandomForestModel(
                trees=trees,
                feature_cols=feature_cols,
                label_col=label_col,
                test_rows=test_rows,
                test_labels=y_test,
                training_rows=len(train_rows),
                classes=sorted(set(y_train), key=repr),
                seed=self.seed,
                workers=max(1, int(getattr(engine.scheduler, "n_workers", 1))),
            )
            self.model_ = model
            return model
        finally:
            if owns_engine:
                engine.close()

    def predict(self, rows):
        if self.model_ is None:
            raise RuntimeError("RandomForestClassifier must be fitted before predict()")
        return self.model_.predict(rows)


class RandomForestModel:
    """Fitted ensemble with prediction, transform, metrics and feature importance."""

    def __init__(
        self,
        *,
        trees,
        feature_cols,
        label_col,
        test_rows,
        test_labels,
        training_rows,
        classes,
        seed,
        workers,
    ):
        self.trees = list(trees)
        self.feature_cols = list(feature_cols)
        self.label_col = label_col
        self.test_rows = list(test_rows)
        self.test_labels = list(test_labels)
        self.training_rows = training_rows
        self.seed = seed
        self.workers = workers
        self.classes_ = list(classes)
        totals = [0.0] * len(self.feature_cols)
        for tree in self.trees:
            for index, value in enumerate(tree.feature_importances_):
                totals[index] += value
        total = sum(totals)
        self.feature_importances_ = {
            name: (totals[index] / total if total else 0.0)
            for index, name in enumerate(self.feature_cols)
        }
        self.training_summary_ = {
            "trees": len(self.trees),
            "training_rows": training_rows,
            "test_rows": len(test_rows),
            "training_tasks": len(self.trees),
            "workers": workers,
            "seed": seed,
        }

    def predict_proba(self, rows):
        records = [dict(row) for row in rows]
        X = _feature_matrix(records, self.feature_cols)
        predictions = [tree.predict(X) for tree in self.trees]
        output = []
        for row_index in range(len(X)):
            votes = Counter(tree_predictions[row_index] for tree_predictions in predictions)
            output.append(
                {
                    label: votes[label] / len(self.trees)
                    for label in self.classes_
                }
            )
        return output

    def predict(self, rows):
        probabilities = self.predict_proba(rows)
        return [
            min(probability, key=lambda label: (-probability[label], repr(label)))
            for probability in probabilities
        ]

    def transform(self, data, *, engine=None, prediction_col: str = "prediction") -> list[dict]:
        records = data.collect(engine) if hasattr(data, "collect") else [dict(row) for row in data]
        predictions = self.predict(records)
        return [
            {**row, prediction_col: prediction}
            for row, prediction in zip(records, predictions)
        ]

    def evaluate(self, rows=None):
        if rows is None:
            records = self.test_rows
            actual = self.test_labels
        else:
            records = [dict(row) for row in rows]
            actual = [row[self.label_col] for row in records]
        if not records:
            raise ValueError("No evaluation rows are available; use a non-zero test_size")
        predicted = self.predict(records)
        return _classification_metrics(actual, predicted)


def _tree_labels(node):
    if node is None:
        return set()
    if node.feature_index is None:
        return {node.prediction}
    return _tree_labels(node.left) | _tree_labels(node.right)
