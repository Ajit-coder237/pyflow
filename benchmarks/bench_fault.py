"""Fault-recovery benchmark: time to finish with and without a failure.

  (a) RemoteScheduler, 3 loopback workers, one killed mid-run
  (b) LocalScheduler (process pool), one worker process killed mid-run
Tasks are fixed-length sleeps so the numbers isolate scheduling/recovery overhead.
"""

import json
import os
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pyflow import LocalScheduler, RemoteScheduler, Task, WorkerServer
from pyflow import _testing as tt

N, SLEEP = 90, 0.05


def remote(kill):
    servers = [WorkerServer(port=0).start() for _ in range(3)]
    rs = RemoteScheduler([("127.0.0.1", s.port) for s in servers], slots_per_worker=2)
    tasks = [Task(f"t{i}", tt.slow, (SLEEP, i)) for i in range(N)]
    if kill:
        threading.Timer(0.3, servers[0].stop).start()
    t0 = time.perf_counter()
    res = rs.run(tasks)
    dt = time.perf_counter() - t0
    for s in servers:
        s.stop()
    return dt, all(r.ok for r in res.values()) and len(res) == N


def local(kill):
    d = tempfile.mkdtemp()
    sch = LocalScheduler(2, use_processes=True)
    sch.run([Task("warm", tt.echo, (0,))])  # exclude pool start-up
    tasks = [Task(f"t{i}", tt.slow, (SLEEP, i)) for i in range(N)]
    if kill:
        tasks.insert(10, Task("boom", tt.crash_once, (os.path.join(d, "m"), "ok")))
    t0 = time.perf_counter()
    res = sch.run(tasks)
    dt = time.perf_counter() - t0
    ok = all(r.ok for r in res.values()) and len(res) == len(tasks)
    restarts = sch.pool_restarts
    sch.shutdown()
    return dt, ok, restarts


if __name__ == "__main__":
    out = {}
    for kill in (False, True):
        dt, ok = remote(kill)
        out[f"remote_{'worker_killed' if kill else 'baseline'}"] = {
            "seconds": round(dt, 2),
            "all_tasks_ok": ok,
        }
    for kill in (False, True):
        dt, ok, rs = local(kill)
        out[f"local_{'process_crash' if kill else 'baseline'}"] = {
            "seconds": round(dt, 2),
            "all_tasks_ok": ok,
            "pool_restarts": rs,
        }
    print(json.dumps(out, indent=1))
