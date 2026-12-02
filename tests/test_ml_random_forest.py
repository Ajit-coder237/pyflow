"""Correctness and scheduler-integration tests for PyFlow MLlib 0.1."""

import pytest

from pyflow import DataFrame, Executor, PyFlowConfig
from pyflow.ml import (
    DecisionTreeClassifier,
    Pipeline,
    RandomForestClassifier,
    train_test_split,
)
from helpers import write_csv


def _dataset(tmp_path, rows=160):
    records = []
    for index in range(rows):
        x1 = (index % 20) / 20
        x2 = ((index * 7) % 20) / 20
        x3 = ((index * 11) % 20) / 20
        x4 = ((index * 13) % 20) / 20
        label = "high" if x1 + x2 >= 1.0 else "low"
        records.append([x1, x2, x3, x4, label])
    path = write_csv(
        str(tmp_path / "classification.csv"),
        ["x1", "x2", "x3", "x4", "label"],
        records,
    )
    return path


def test_decision_tree_learns_a_numeric_threshold():
    X = [[float(index)] for index in range(20)]
    y = ["low" if index < 10 else "high" for index in range(20)]
    tree = DecisionTreeClassifier(max_depth=3, max_features=None).fit(X, y, seed=7)
    assert tree.predict(X) == y
    assert tree.feature_importances_ == [1.0]


def test_train_test_split_is_deterministic_and_disjoint():
    rows = [{"id": index} for index in range(20)]
    train_a, test_a = train_test_split(rows, test_size=0.25, seed=9)
    train_b, test_b = train_test_split(rows, test_size=0.25, seed=9)
    assert train_a == train_b
    assert test_a == test_b
    assert len(train_a) == 15
    assert len(test_a) == 5
    assert not ({row["id"] for row in train_a} & {row["id"] for row in test_a})


def test_random_forest_pipeline_trains_tree_tasks_through_pyflow(tmp_path):
    path = _dataset(tmp_path)
    config = PyFlowConfig(
        n_workers=3,
        use_processes=False,
        memory_budget_bytes=128 << 20,
        preflight_enabled=True,
        preflight_sample_fraction=0.1,
    )
    data = DataFrame.read_csv(path, config=config)
    pipeline = Pipeline(
        stages=[
            RandomForestClassifier(
                n_estimators=12,
                max_depth=6,
                max_features="sqrt",
                seed=17,
            )
        ]
    )

    with Executor(config=config) as engine:
        model = pipeline.fit(
            data,
            label_col="label",
            feature_cols=["x1", "x2", "x3", "x4"],
            engine=engine,
            test_size=0.25,
        )
        metrics = model.evaluate()
        predictions = model.transform(data, engine=engine)

    assert model.training_summary_["trees"] == 12
    assert model.training_summary_["training_tasks"] == 12
    assert model.training_summary_["workers"] == 3
    assert metrics["accuracy"] >= 0.85
    assert metrics["f1_macro"] >= 0.80
    assert len(predictions) == 160
    assert all("prediction" in row for row in predictions)
    assert abs(sum(model.feature_importances_.values()) - 1.0) < 1e-9


def test_random_forest_is_deterministic_across_worker_counts(tmp_path):
    path = _dataset(tmp_path, rows=100)
    data = DataFrame.read_csv(path)
    predictions = []
    for workers in (1, 3):
        config = PyFlowConfig(n_workers=workers, use_processes=False)
        with Executor(config=config) as engine:
            model = RandomForestClassifier(n_estimators=8, max_depth=5, seed=31).fit(
                data,
                label_col="label",
                feature_cols=["x1", "x2", "x3", "x4"],
                engine=engine,
                test_size=0.2,
            )
            predictions.append(model.predict(data.collect(engine)))
    assert predictions[0] == predictions[1]


def test_random_forest_rejects_non_numeric_features_before_dispatch(tmp_path):
    path = write_csv(
        str(tmp_path / "bad.csv"),
        ["feature", "label"],
        [["not-numeric", "a"], ["also-bad", "b"], ["bad", "a"]],
    )
    data = DataFrame.read_csv(path)
    config = PyFlowConfig(n_workers=1, use_processes=False)
    with Executor(config=config) as engine:
        with pytest.raises(ValueError, match="must be numeric"):
            RandomForestClassifier(n_estimators=2).fit(
                data,
                label_col="label",
                feature_cols=["feature"],
                engine=engine,
            )


def test_pipeline_requires_a_supported_terminal_estimator():
    with pytest.raises(ValueError, match="at least one stage"):
        Pipeline([])
    with pytest.raises(TypeError, match="RandomForestClassifier"):
        Pipeline([object()])


def test_random_forest_dispatches_picklable_tree_tasks_to_process_workers(tmp_path):
    path = _dataset(tmp_path, rows=80)
    data = DataFrame.read_csv(path)
    config = PyFlowConfig(n_workers=2, use_processes=True)
    with Executor(config=config) as engine:
        model = RandomForestClassifier(n_estimators=4, max_depth=4, seed=5).fit(
            data,
            label_col="label",
            feature_cols=["x1", "x2", "x3", "x4"],
            engine=engine,
            test_size=0.2,
        )
    assert model.training_summary_["trees"] == 4
    assert model.training_summary_["workers"] == 2


def test_random_forest_model_preflight_blocks_before_full_data_collection(tmp_path, monkeypatch):
    from pyflow import PreflightBlockedError

    path = _dataset(tmp_path, rows=80)
    data = DataFrame.read_csv(path)
    config = PyFlowConfig(
        n_workers=2,
        use_processes=False,
        memory_budget_bytes=64 << 20,
        preflight_enabled=True,
        preflight_sample_fraction=0.1,
    )
    engine = Executor(config=config)
    try:
        report = engine.preflight(data._plan)
        assert report.sizing_verdict == "OPTIMAL"
        # Simulate a large source after the bounded sample; keep the cached report key
        # stable so the estimator's own model-stage budget check is exercised.
        report.total_source_rows = 100_000

        def reject_full_collection(*_args, **_kwargs):
            raise AssertionError("model preflight must run before full data collection")

        monkeypatch.setattr(data, "collect", reject_full_collection)
        estimator = RandomForestClassifier(
            n_estimators=48,
            max_depth=None,
            seed=13,
        )
        with pytest.raises(PreflightBlockedError, match="Random Forest training working set"):
            estimator.fit(
                data,
                label_col="label",
                feature_cols=["x1", "x2", "x3", "x4"],
                engine=engine,
                test_size=0.2,
            )
        assert report.additional_estimates == {}
        assert not engine.last_preflight_report.blocking_issues

        # A blocked model-specific estimate must not poison the reusable data-plan report.
        report.total_source_rows = 80
        monkeypatch.undo()
        small_model = RandomForestClassifier(n_estimators=4, max_depth=4, seed=13).fit(
            data,
            label_col="label",
            feature_cols=["x1", "x2", "x3", "x4"],
            engine=engine,
            test_size=0.2,
        )
        assert small_model.training_summary_["trees"] == 4
        assert "random_forest_training_peak_bytes" in engine.last_preflight_report.additional_estimates
    finally:
        engine.close()


def test_random_forest_preflight_blocks_missing_model_columns_before_collection(tmp_path, monkeypatch):
    from pyflow import PreflightBlockedError

    data = DataFrame.read_csv(_dataset(tmp_path, rows=80))
    config = PyFlowConfig(
        n_workers=1,
        use_processes=False,
        memory_budget_bytes=64 << 20,
        preflight_enabled=True,
        preflight_sample_fraction=0.1,
    )
    engine = Executor(config=config)
    try:
        engine.preflight(data._plan)

        def reject_full_collection(*_args, **_kwargs):
            raise AssertionError("missing model columns must block before full collection")

        monkeypatch.setattr(data, "collect", reject_full_collection)
        with pytest.raises(PreflightBlockedError, match="missing input column"):
            RandomForestClassifier(n_estimators=4).fit(
                data,
                label_col="unknown_target",
                feature_cols=["x1", "x2"],
                engine=engine,
            )
    finally:
        engine.close()
