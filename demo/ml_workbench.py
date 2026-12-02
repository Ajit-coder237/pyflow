"""Reproducible PyFlow MLlib Random Forest demonstration workload."""

from __future__ import annotations

import csv
import random
import tempfile
import time
from pathlib import Path


def run_random_forest_demo(
    *, rows: int = 500, workers: int = 2, n_estimators: int = 16, max_depth: int = 6
):
    """Generate a deterministic dataset and train a scheduler-backed forest."""
    from pyflow import DataFrame, Executor, PyFlowConfig
    from pyflow.ml import Pipeline, RandomForestClassifier

    if rows < 100:
        raise ValueError("The ML demo requires at least 100 rows")
    rng = random.Random(20261202)
    feature_cols = ["age", "tenure_months", "monthly_spend", "support_calls"]
    with tempfile.TemporaryDirectory(prefix="pyflow_mllib_") as tmp:
        path = Path(tmp) / "customer_churn.csv"
        with path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=[*feature_cols, "churn"])
            writer.writeheader()
            for _ in range(rows):
                age = rng.randint(18, 75)
                tenure = rng.randint(1, 72)
                spend = round(rng.uniform(15, 220), 2)
                calls = rng.randint(0, 8)
                high_risk = (calls >= 5 and tenure < 24) or (spend > 160 and tenure < 12)
                churn = "churn" if high_risk else "stay"
                if rng.random() < 0.06:
                    churn = "stay" if churn == "churn" else "churn"
                writer.writerow(
                    {
                        "age": age,
                        "tenure_months": tenure,
                        "monthly_spend": spend,
                        "support_calls": calls,
                        "churn": churn,
                    }
                )

        config = PyFlowConfig(
            n_workers=max(1, min(int(workers), 4)),
            use_processes=True,
            chunk_size=1024,
            memory_budget_bytes=256 << 20,
            adaptive=True,
            preflight_enabled=True,
            preflight_sample_fraction=0.1,
            preflight_block_on_uncertain=True,
            preflight_require_sizing=True,
        )
        import inspect
        import pyflow
        from dataclasses import fields

        print("=== PYFLOW DEPLOYMENT DIAGNOSTICS ===")
        print("PyFlow imported from:", pyflow.__file__)
        print("Config source:", inspect.getfile(PyFlowConfig))
        print("Config fields:", [f.name for f in fields(PyFlowConfig)])
        print("Config signature:", inspect.signature(PyFlowConfig))
        print("=====================================")
        data = DataFrame.read_csv(str(path), config=config)
        pipeline = Pipeline(
            stages=[
                RandomForestClassifier(
                    n_estimators=max(1, min(int(n_estimators), 48)),
                    max_depth=max(2, min(int(max_depth), 12)),
                    max_features="sqrt",
                    min_samples_leaf=2,
                    seed=42,
                )
            ]
        )
        with Executor(config=config) as engine:
            preflight = engine.preflight(data._plan)
            started = time.perf_counter()
            model = pipeline.fit(
                data,
                label_col="churn",
                feature_cols=feature_cols,
                engine=engine,
                test_size=0.25,
            )
            preflight = engine.last_preflight_report or preflight
            predictions = model.transform(data, engine=engine)
            elapsed = time.perf_counter() - started
            metrics = model.evaluate()
            stage_stats = list(engine.stats)

        return {
            "rows": rows,
            "metrics": metrics,
            "predictions": predictions[:20],
            "feature_importances": model.feature_importances_,
            "training_summary": model.training_summary_,
            "preflight_report": preflight,
            "elapsed_seconds": elapsed,
            "stage_stats": stage_stats,
            "feature_cols": feature_cols,
            "engine": "PyFlow LocalScheduler",
            "execution_mode": "process workers",
        }
