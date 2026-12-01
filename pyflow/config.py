"""Global and per-engine configuration."""

from __future__ import annotations
import math
import os
from dataclasses import dataclass, replace


@dataclass
class PyFlowConfig:
    # --- parallelism -------------------------------------------------
    n_workers: int = max(1, (os.cpu_count() or 2) - 1)
    use_processes: bool = True
    max_retries: int = 2

    # --- data layout -------------------------------------------------
    chunk_size: int = 50_000  # rows per Chunk (unit of streaming)
    scan_split_bytes: int | None = None  # CSV byte-range size; None = auto

    column_pruning: bool = True  # parse only the CSV columns a plan uses
    predicate_pushdown: bool = True  # push filters below joins/projects

    # --- shuffle / adaptive execution (modelled on Spark AQE) ---------
    adaptive: bool = True  # runtime coalescing + skew handling
    num_partitions: int = 4  # static mode: reduce partitions
    initial_buckets: int = 64  # adaptive mode: fine-grained buckets
    target_partition_bytes: int = 64 << 20  # advisory size after coalescing
    min_partition_bytes: int = 1 << 20  # never coalesce below this target
    skew_factor: float = 3.0  # partition > factor * median => skewed
    skew_min_bytes: int = 8 << 20  # ... and larger than this
    broadcast_threshold_bytes: int = 8 << 20  # auto-broadcast small join side (0 = off)

    # --- memory-aware execution ---------------------------------------
    memory_budget_bytes: int | None = None  # total across workers; None = off
    inline_result_bytes: int = 8 << 20  # bigger task outputs go to disk
    shuffle_dir: str | None = None
    telemetry_path: str | None = None
    ai_model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

    # --- execution preflight gate ------------------------------------
    preflight_enabled: bool = False
    preflight_sample_fraction: float = 0.02
    preflight_block_on_uncertain: bool = True
    preflight_require_sizing: bool = True

    verbose: bool = False

    def __post_init__(self):
        self._validate()

    def _validate(self):
        if self.n_workers < 1:
            raise ValueError(f"n_workers must be >= 1, got {self.n_workers}")
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {self.max_retries}")
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}")
        if self.num_partitions < 1:
            raise ValueError(f"num_partitions must be >= 1, got {self.num_partitions}")
        if self.initial_buckets < 1:
            raise ValueError(f"initial_buckets must be >= 1, got {self.initial_buckets}")
        if self.skew_factor <= 1.0:
            raise ValueError(f"skew_factor must be > 1.0, got {self.skew_factor}")
        if self.broadcast_threshold_bytes < 0:
            raise ValueError(
                f"broadcast_threshold_bytes must be >= 0, got {self.broadcast_threshold_bytes}"
            )
        if self.memory_budget_bytes is not None and self.memory_budget_bytes < 1:
            raise ValueError(
                f"memory_budget_bytes must be >= 1 or None, got {self.memory_budget_bytes}"
            )
        if self.telemetry_path is not None:
            try:
                path = os.fspath(self.telemetry_path)
            except TypeError as exc:
                raise TypeError("telemetry_path must be a .jsonl path or None") from exc
            if not isinstance(path, str) or not path.strip():
                raise ValueError("telemetry_path must be a non-empty .jsonl path")
            if os.path.splitext(path)[1].lower() != ".jsonl":
                raise ValueError("telemetry_path must have a .jsonl extension")
            self.telemetry_path = path
        if not isinstance(self.ai_model_id, str) or not self.ai_model_id.strip():
            raise ValueError("ai_model_id must be a non-empty string")
        if not isinstance(self.preflight_enabled, bool):
            raise TypeError("preflight_enabled must be a bool")
        if (
            isinstance(self.preflight_sample_fraction, bool)
            or not isinstance(self.preflight_sample_fraction, (int, float))
            or not math.isfinite(self.preflight_sample_fraction)
            or not 0.0 <= self.preflight_sample_fraction <= 1.0
        ):
            raise ValueError("preflight_sample_fraction must be between 0.0 and 1.0")
        if not isinstance(self.preflight_block_on_uncertain, bool):
            raise TypeError("preflight_block_on_uncertain must be a bool")
        if not isinstance(self.preflight_require_sizing, bool):
            raise TypeError("preflight_require_sizing must be a bool")

    def copy(self, **kw) -> "PyFlowConfig":
        return replace(self, **kw)


_default = PyFlowConfig()


def get_config() -> PyFlowConfig:
    return _default


def set_config(**kwargs) -> PyFlowConfig:
    for k, v in kwargs.items():
        if not hasattr(_default, k):
            raise AttributeError(f"Unknown PyFlowConfig field: {k}")
        setattr(_default, k, v)
    _default._validate()
    return _default
