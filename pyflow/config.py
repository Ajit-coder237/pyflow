"""Global and per-engine configuration."""
from __future__ import annotations
import os
from dataclasses import dataclass, replace


@dataclass
class PyFlowConfig:
    # --- parallelism -------------------------------------------------
    n_workers: int = max(1, (os.cpu_count() or 2) - 1)
    use_processes: bool = True
    max_retries: int = 2

    # --- data layout -------------------------------------------------
    chunk_size: int = 50_000              # rows per Chunk (unit of streaming)
    scan_split_bytes: int | None = None   # CSV byte-range size; None = auto

    column_pruning: bool = True           # parse only the CSV columns a plan uses

    # --- shuffle / adaptive execution (modelled on Spark AQE) ---------
    adaptive: bool = True                 # runtime coalescing + skew handling
    num_partitions: int = 4               # static mode: reduce partitions
    initial_buckets: int = 64             # adaptive mode: fine-grained buckets
    target_partition_bytes: int = 64 << 20   # advisory size after coalescing
    min_partition_bytes: int = 1 << 20       # never coalesce below this target
    skew_factor: float = 3.0              # partition > factor * median => skewed
    skew_min_bytes: int = 8 << 20         # ... and larger than this

    # --- memory-aware execution ---------------------------------------
    memory_budget_bytes: int | None = None   # total across workers; None = off
    inline_result_bytes: int = 8 << 20       # bigger task outputs go to disk
    shuffle_dir: str | None = None

    verbose: bool = False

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
    return _default
