"""Guardrails for model-generated Preflight advice."""

import sys
import types
from unittest.mock import Mock, patch

from pyflow.ai_auditor import run_ai_audit
from pyflow.preflight import PreflightReport


def test_ai_output_cannot_escalate_warning_or_replace_pandas_with_locals():
    report = PreflightReport(
        sizing_verdict="TOO_SMALL",
        estimated_peak_bytes=25 << 20,
        estimated_peak_range=(11 << 20, 60 << 20),
        task_budget_bytes=8 << 20,
        num_workers=1,
        warnings=["Estimated peak exceeds the per-worker budget."],
        udf_issues=[
            "risky_transform: imports heavyweight module 'pandas' inside the callable."
        ],
    )
    generated = (
        "- **Blocking Issue:** memory use exceeds the configured budget.\n"
        "- Increase memory_budget_bytes based on the reported sizing estimate.\n"
        "- Replace pandas with local variables instead of importing it."
    )
    generator = Mock(return_value=[{"generated_text": generated}])
    transformers = types.ModuleType("transformers")
    transformers.pipeline = Mock(return_value=generator)

    with patch.dict(sys.modules, {"torch": types.ModuleType("torch"), "transformers": transformers}):
        insights = run_ai_audit(report, model_id="test/local-model")

    assert "Blocking Issue" not in insights
    assert "Replace pandas with local variables" not in insights
    assert "Increase memory_budget_bytes" in insights
    assert "Authoritative Preflight status: sizing verdict=TOO_SMALL" in insights
    assert "deterministic blocking issues=none" in insights
    assert "move heavyweight imports out of row-level callables" in insights


def test_ai_output_preserves_real_deterministic_blockers():
    report = PreflightReport(
        sizing_verdict="STATIC_ONLY",
        blocking_issues=["Project references missing column: customer_id."],
    )
    generator = Mock(
        return_value=[{"generated_text": "- Check the missing column before proceeding."}]
    )
    transformers = types.ModuleType("transformers")
    transformers.pipeline = Mock(return_value=generator)

    with patch.dict(sys.modules, {"torch": types.ModuleType("torch"), "transformers": transformers}):
        insights = run_ai_audit(report, model_id="test/local-model")

    assert insights.startswith("- Check the missing column before proceeding.")
    assert "deterministic blocking issues=Project references missing column: customer_id." in insights
