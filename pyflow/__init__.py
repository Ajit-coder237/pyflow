"""PyFlow: a lightweight, memory-aware distributed data processing engine."""

from .config import PyFlowConfig, get_config, set_config
from .dataframe import DataFrame, GroupByFrame, stop
from .executor import Executor
from .distributed import WorkerServer, RemoteScheduler
from .scheduler import LocalScheduler, Task, TaskResult
from .preflight import PreflightBlockedError, PreflightReport

__version__ = "0.3.0"
__all__ = [
    "DataFrame",
    "GroupByFrame",
    "Executor",
    "stop",
    "PyFlowConfig",
    "get_config",
    "set_config",
    "WorkerServer",
    "RemoteScheduler",
    "LocalScheduler",
    "Task",
    "TaskResult",
    "PreflightReport",
    "PreflightBlockedError",
]
