"""Local task scheduler: process or thread pool, retries, and crash recovery."""
from __future__ import annotations
import multiprocessing as mp
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Task:
    id: str
    fn: Callable
    args: tuple = ()


@dataclass
class TaskResult:
    id: str
    ok: bool
    value: Any = None
    error: str = ""


class LocalScheduler:
    """Runs tasks on a pool. A worker process that dies (OOM-kill, segfault,
    os._exit) breaks a ProcessPoolExecutor; we rebuild the pool and retry the
    tasks that were lost instead of failing the whole job."""

    shared_fs = True       # workers and driver see the same filesystem

    def __init__(self, n_workers: int = 4, use_processes: bool = True,
                 max_retries: int = 2):
        self.n_workers = max(1, int(n_workers))
        self.use_processes = use_processes
        self.max_retries = max_retries
        self._executor = None
        self.pool_restarts = 0

    def _get_executor(self):
        if self._executor is None:
            if self.use_processes:
                # 'spawn': fork after threads/sockets exist is unsafe
                self._executor = ProcessPoolExecutor(
                    max_workers=self.n_workers, mp_context=mp.get_context("spawn"))
            else:
                self._executor = ThreadPoolExecutor(max_workers=self.n_workers)
        return self._executor

    def _reset(self):
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
            self.pool_restarts += 1

    def run(self, tasks: list[Task]) -> dict[str, TaskResult]:
        results: dict[str, TaskResult] = {}
        attempts = {t.id: 0 for t in tasks}
        pending = list(tasks)
        while pending:
            ex = self._get_executor()
            futs, retry, broken = {}, [], False
            try:
                for t in pending:
                    futs[ex.submit(t.fn, *t.args)] = t
            except BrokenProcessPool:
                broken = True
            submitted = {t.id for t in futs.values()}
            retry.extend(t for t in pending if t.id not in submitted)
            for fut in as_completed(futs):
                t = futs[fut]
                try:
                    results[t.id] = TaskResult(t.id, True, fut.result())
                except BrokenProcessPool:
                    broken = True
                    attempts[t.id] += 1
                    if attempts[t.id] <= self.max_retries + 1:   # pool loss is not the task's fault
                        retry.append(t)
                    else:
                        results[t.id] = TaskResult(t.id, False, error=traceback.format_exc())
                except Exception:
                    attempts[t.id] += 1
                    if attempts[t.id] <= self.max_retries:
                        retry.append(t)
                    else:
                        results[t.id] = TaskResult(t.id, False, error=traceback.format_exc())
            if broken:
                self._reset()
            pending = retry
        return results

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
