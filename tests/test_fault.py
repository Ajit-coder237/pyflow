"""Fault tolerance: retries, crashed worker processes, dead/hostile TCP workers."""

import threading
import time

import pytest

from pyflow import (
    DataFrame,
    LocalScheduler,
    PyFlowConfig,
    Executor,
    RemoteScheduler,
    Task,
    WorkerServer,
)
from pyflow import _testing as tt
from helpers import assert_same_rows, make_people, people_csv, ref_groupby, ref_join, write_csv


# ---------------------- local scheduler --------------------------------
def test_transient_failure_is_retried(tmp_path):
    s = LocalScheduler(2, use_processes=False, max_retries=2)
    r = s.run([Task("a", tt.flaky, (str(tmp_path / "m"), 42))])
    assert r["a"].ok and r["a"].value == 42
    s.shutdown()


def test_deterministic_failure_surfaces_traceback():
    s = LocalScheduler(2, use_processes=False, max_retries=1)
    r = s.run([Task("x", tt.always_fail, ()), Task("y", tt.echo, (7,))])
    assert not r["x"].ok and "deterministic failure" in r["x"].error
    assert r["y"].ok and r["y"].value == 7  # one bad task does not poison the rest
    s.shutdown()


def test_worker_process_crash_is_recovered(tmp_path):
    """os._exit in a worker breaks the whole ProcessPoolExecutor; we rebuild and retry."""
    s = LocalScheduler(2, use_processes=True, max_retries=2)
    tasks = [Task(f"t{i}", tt.echo, (i,)) for i in range(6)]
    tasks.append(Task("boom", tt.crash_once, (str(tmp_path / "crash"), "survived")))
    r = s.run(tasks)
    assert all(v.ok for v in r.values()), {k: v.error for k, v in r.items() if not v.ok}
    assert r["boom"].value == "survived"
    assert [r[f"t{i}"].value for i in range(6)] == list(range(6))
    assert s.pool_restarts >= 1
    s.shutdown()


def test_executor_reports_user_errors_clearly(tmp_path):
    p = people_csv(str(tmp_path), make_people(50))
    with Executor(config=PyFlowConfig(use_processes=False, n_workers=2, max_retries=0)) as eng:
        with pytest.raises(RuntimeError, match="Unknown column"):
            DataFrame.read_csv(p).select("id", "nope").collect(engine=eng)
        with pytest.raises(RuntimeError, match="Unknown column"):
            df = DataFrame.read_csv(p)
            df.filter(df["nope"] > 1).collect(engine=eng)


# ---------------------- remote scheduler -------------------------------
@pytest.fixture
def workers():
    servers = [WorkerServer(port=0).start() for _ in range(3)]
    yield servers
    for s in servers:
        s.stop()


def addrs(servers):
    return [("127.0.0.1", s.port) for s in servers]


def test_remote_runs_all_tasks(workers):
    rs = RemoteScheduler(addrs(workers))
    res = rs.run([Task(f"t{i}", tt.echo, (i,)) for i in range(60)])
    assert all(r.ok for r in res.values()) and [res[f"t{i}"].value for i in range(60)] == list(
        range(60)
    )


def test_remote_retries_task_errors(workers, tmp_path):
    rs = RemoteScheduler(addrs(workers), max_retries=2)
    res = rs.run([Task("f", tt.flaky, (str(tmp_path / "m"), "ok"))])
    assert res["f"].ok and res["f"].value == "ok"
    res = rs.run([Task("bad", tt.always_fail, ())])
    assert not res["bad"].ok and "deterministic failure" in res["bad"].error


def test_remote_survives_worker_killed_mid_run(workers):
    rs = RemoteScheduler(addrs(workers), slots_per_worker=2)
    tasks = [Task(f"t{i}", tt.slow, (0.03, i)) for i in range(60)]
    killer = threading.Timer(0.25, workers[0].stop)
    killer.start()
    t0 = time.time()
    res = rs.run(tasks)
    killer.join()
    assert all(r.ok for r in res.values()), [r.error for r in res.values() if not r.ok][:2]
    assert sorted(r.value for r in res.values()) == list(range(60))
    assert ("127.0.0.1", workers[0].port) in rs.dead_workers
    assert time.time() - t0 < 20


def test_remote_all_workers_dead_fails_fast_not_forever():
    s = WorkerServer(port=0).start()
    addr = [("127.0.0.1", s.port)]
    s.stop()
    rs = RemoteScheduler(addr, connect_timeout=0.5)
    t0 = time.time()
    res = rs.run([Task("a", tt.echo, (1,)), Task("b", tt.echo, (2,))])
    assert not any(r.ok for r in res.values()) and time.time() - t0 < 10


def test_hmac_token_authenticates_and_rejects():
    s = WorkerServer(port=0, token="secret").start()
    try:
        good = RemoteScheduler([("127.0.0.1", s.port)], token="secret")
        assert good.run([Task("a", tt.echo, (5,))])["a"].value == 5
        t0 = time.time()
        bad = RemoteScheduler([("127.0.0.1", s.port)], token="wrong", connect_timeout=1)
        res = bad.run([Task("a", tt.echo, (5,))])
        assert not res["a"].ok and time.time() - t0 < 15  # no livelock
        none = RemoteScheduler([("127.0.0.1", s.port)], connect_timeout=1)
        assert not none.run([Task("a", tt.echo, (5,))])["a"].ok
    finally:
        s.stop()


def test_worker_with_process_pool(tmp_path):
    s = WorkerServer(port=0, n_procs=2).start()
    try:
        rs = RemoteScheduler([("127.0.0.1", s.port)])
        res = rs.run([Task(f"t{i}", tt.echo, (i,)) for i in range(6)])
        assert [res[f"t{i}"].value for i in range(6)] == list(range(6))
    finally:
        s.stop()


def test_full_query_over_remote_workers_with_a_worker_dying(workers, tmp_path):
    rows = make_people(900, seed=21)
    lp = people_csv(str(tmp_path), rows)
    right = [{"k_str": f"key{i}", "w": i} for i in range(17)]
    rp = write_csv(str(tmp_path / "r.csv"), ["k_str", "w"], [[r["k_str"], r["w"]] for r in right])
    rs = RemoteScheduler(addrs(workers), slots_per_worker=2)
    cfg = PyFlowConfig(chunk_size=60, scan_split_bytes=2500, use_processes=False)
    with Executor(scheduler=rs, config=cfg) as eng:
        threading.Timer(0.05, workers[1].stop).start()
        agg = (
            DataFrame.read_csv(lp)
            .groupby("k_str")
            .agg(s=("y", "sum"), n=("*", "count"))
            .collect(engine=eng)
        )
        joined = DataFrame.read_csv(lp).join(DataFrame.read_csv(rp), on="k_str").collect(engine=eng)
        assert all(s["disk_shuffle_bytes"] == 0 for s in eng.stats if "disk_shuffle_bytes" in s)
    assert_same_rows(agg, ref_groupby(rows, ["k_str"], [("s", "y", "sum"), ("n", "*", "count")]))
    assert_same_rows(joined, ref_join(rows, right, ["k_str"], "inner"))
