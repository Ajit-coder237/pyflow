"""Minimal estimator pipeline API for PyFlow ML."""

from __future__ import annotations

from .random_forest import RandomForestClassifier, RandomForestModel


class Pipeline:
    """Compose an estimator into a reproducible fit/split/evaluate workflow.

    MLlib 0.1 supports one terminal estimator stage. The stages list is retained
    as the public extension point for preprocessing transformers in later releases.
    """

    def __init__(self, stages):
        self.stages = list(stages)
        if not self.stages:
            raise ValueError("Pipeline requires at least one stage")
        if len(self.stages) != 1:
            raise NotImplementedError(
                "PyFlow MLlib 0.1 currently supports one estimator stage; "
                "preprocessing transformers are planned for a later release"
            )
        if not isinstance(self.stages[-1], RandomForestClassifier):
            raise TypeError("The final pipeline stage must be a RandomForestClassifier")

    def fit(
        self,
        data,
        *,
        label_col: str,
        feature_cols: list[str] | None = None,
        engine=None,
        test_size: float = 0.2,
    ) -> "PipelineModel":
        estimator = self.stages[-1]
        fitted = estimator.fit(
            data,
            label_col=label_col,
            feature_cols=feature_cols,
            engine=engine,
            test_size=test_size,
        )
        return PipelineModel(fitted)


class PipelineModel:
    """Fitted pipeline facade over a trained PyFlow ML estimator."""

    def __init__(self, model: RandomForestModel):
        self.model = model

    @property
    def feature_importances_(self):
        return self.model.feature_importances_

    @property
    def training_summary_(self):
        return self.model.training_summary_

    def predict(self, rows):
        return self.model.predict(rows)

    def predict_proba(self, rows):
        return self.model.predict_proba(rows)

    def transform(self, data, *, engine=None, prediction_col: str = "prediction"):
        return self.model.transform(data, engine=engine, prediction_col=prediction_col)

    def evaluate(self, rows=None):
        return self.model.evaluate(rows)
