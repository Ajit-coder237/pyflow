# PyFlow MLlib 0.1 — Random Forest classification

PyFlow MLlib 0.1 adds a native, pure-Python Random Forest classifier that uses the
existing PyFlow scheduler to train independent decision trees as tasks. It does not
depend on scikit-learn, NumPy, pandas, or another machine-learning runtime.

## Quick start

```python
from pyflow import DataFrame, Executor, PyFlowConfig
from pyflow.ml import Pipeline, RandomForestClassifier

config = PyFlowConfig(
    n_workers=4,
    use_processes=True,
    memory_budget_bytes=256 << 20,
    preflight_enabled=True,
    preflight_sample_fraction=0.05,
)

data = DataFrame.read_csv("customer_churn.csv")

pipeline = Pipeline(stages=[
    RandomForestClassifier(
        n_estimators=24,
        max_depth=8,
        max_features="sqrt",
        min_samples_leaf=2,
        seed=42,
    )
])

with Executor(config=config) as engine:
    model = pipeline.fit(
        data,
        label_col="churn",
        feature_cols=["age", "tenure_months", "monthly_spend", "support_calls"],
        engine=engine,
        test_size=0.2,
    )
    print(model.evaluate())
    predictions = model.transform(data, engine=engine)

print(model.feature_importances_)
```

The DataFrame scan is executed by PyFlow. The classifier creates one independent
training task per tree and dispatches those tasks through `Executor.run_tasks()`,
which delegates to the same configured scheduler used by the data engine.

## What is implemented

- CART decision trees with Gini impurity and binary threshold splits.
- Bootstrap sampling per tree.
- Random feature subsets at each split (`"sqrt"`, `"log2"`, integer, float, or `None`).
- Deterministic seeds for train/test splitting and tree construction.
- Scheduler-backed parallel tree training.
- Majority-vote classification and class vote probabilities.
- Macro precision, recall and F1, accuracy, per-class metrics, and confusion matrix.
- Normalized feature importance aggregated across trees.
- A minimal `Pipeline` / `PipelineModel` interface.

## Current boundaries

This is an intentionally small first release, not a complete Spark MLlib replacement.

- The training DataFrame is collected to the driver before the tree tasks are dispatched.
  Independent tree fitting is parallel; partitioned/out-of-core training is not implemented.
- Predictors must be finite numeric values. Missing and categorical predictor values
  require preprocessing that is not yet included.
- When preflight is enabled and feature columns are explicit, MLlib adds a heuristic
  estimate for retained trees and concurrent worker workspaces before full data collection.
  It is a conservative estimate, not yet calibrated against a broad model-training benchmark.
- The initial `Pipeline` accepts one terminal `RandomForestClassifier` stage. General
  transformer stages, `VectorAssembler`, `StringIndexer`, regression, cross-validation,
  persistence, and model serialization are future work.
- The demonstration uses the local thread scheduler for portability. The estimator uses
  PyFlow's scheduler abstraction, but remote-cluster performance has not yet been benchmarked.
- Feature importance is impurity-based and should be treated as a model diagnostic, not
  causal evidence.

## Validation

The tests cover threshold learning, deterministic splitting, numeric-input validation,
scheduler-backed task counts, worker-count reproducibility, and the full DataFrame-to-model
pipeline. The live Streamlit MLlib page uses a generated classification dataset so the
demonstration does not depend on an external download.
