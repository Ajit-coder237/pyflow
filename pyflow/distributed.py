"""TCP worker server + pull-based remote scheduler.

Wire protocol:  4-byte big-endian length || [32-byte HMAC-SHA256] || pickled payload
Task payload:   (task_id, fn, args)         Result payload: (task_id, ok, value, error)

SECURITY: unpickling executes code. Only run workers on networks you trust. Workers
bind to 127.0.0.1 by default; set a shared ``token`` on both sides to authenticate
every frame with an HMAC *before* anything is unpickled. A token authenticates peers
but does not encrypt traffic or sandbox tasks.

Scheduling is pull-based: each (worker, slot) connection takes the next task from a
shared queue when it is free, so fast workers do more work and a dead worker's
in-flight task is simply re-queued for the survivors.
"""

from __future__ import annotations
import argparse
import hashlib
import hmac
import multiprocessing as mp
import pickle
import queue
import socket
import struct
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

from .scheduler import Task, TaskResult

_MAX_FRAME = 1 << 31


# ----------------------------- framing --------------------------------
def _send(sock: socket.socket, obj, token: bytes | None = None) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    mac = hmac.new(token, data, hashlib.sha256).digest() if token else b""
    sock.sendall(struct.pack("!I", len(data)) + mac + data)


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        piece = sock.recv(min(1 << 20, n - len(buf)))
        if not piece:
            return None
        buf += piece
    return bytes(buf)


def _recv(sock: socket.socket, token: bytes | None = None):
    header = _recv_exact(sock, 4)
    if header is None:
        return None
    (size,) = struct.unpack("!I", header)
    if size > _MAX_FRAME:
        raise ConnectionError("frame too large")
    mac = _recv_exact(sock, 32) if token else b""
    body = _recv_exact(sock, size)
    if body is None or (token and mac is None):
        return None
    if token and not hmac.compare_digest(mac, hmac.new(token, body, hashlib.sha256).digest()):
        raise PermissionError("bad HMAC: wrong token or corrupted frame")
    return pickle.loads(body)


def _hello(token) -> bytes:
    return b"PF1" + (b"A" if token else b"N")


def _tok(token) -> bytes | None:
    if token is None:
        return None
    return token if isinstance(token, bytes) else str(token).encode()


# ----------------------------- worker ---------------------------------
def _call(fn, args):
    return fn(*args)


class WorkerServer:
    """Executes tasks. n_procs=0 runs them in handler threads (GIL-bound);
    n_procs>0 uses a spawn process pool for real CPU parallelism."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0, n_procs: int = 0, token=None):
        self.host, self.port, self.n_procs = host, port, n_procs
        self.token = _tok(token)
        self._sock: socket.socket | None = None
        self._pool = None
        self._conns: set[socket.socket] = set()
        self._lock = threading.Lock()
        self._stopped = False

    def start(self) -> "WorkerServer":
        if self.n_procs > 0:
            self._pool = ProcessPoolExecutor(self.n_procs, mp_context=mp.get_context("spawn"))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self.port = self._sock.getsockname()[1]
        self._sock.listen(64)
        threading.Thread(target=self._accept_loop, daemon=True).start()
        return self

    def _accept_loop(self):
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            with self._lock:
                self._conns.add(conn)
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket):
        try:
            with conn:
                conn.settimeout(10)
                hello = _recv_exact(conn, 4)  # protocol/auth-mode handshake
                conn.settimeout(None)
                if hello != _hello(self.token):
                    return  # mismatched auth mode: close at once
                while True:
                    try:
                        payload = _recv(conn, self.token)
                    except (PermissionError, ConnectionError, OSError, pickle.UnpicklingError):
                        return
                    if payload is None:
                        return
                    task_id, fn, args = payload
                    try:
                        if self._pool is not None:
                            value = self._pool.submit(_call, fn, args).result()
                        else:
                            value = fn(*args)
                        reply = (task_id, True, value, "")
                    except Exception:
                        reply = (task_id, False, None, traceback.format_exc())
                    try:
                        _send(conn, reply, self.token)
                    except OSError:
                        return
        finally:
            with self._lock:
                self._conns.discard(conn)

    def stop(self):
        """Stop accepting and drop live connections (simulates a worker crash)."""
        self._stopped = True
        if self._sock is not None:
            try:
                # shutdown() wakes a thread blocked in accept(); close() alone does not
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self._sock.close()
            except OSError:
                pass
        with self._lock:
            conns = list(self._conns)
        for c in conns:
            try:
                c.shutdown(socket.SHUT_RDWR)
                c.close()
            except OSError:
                pass
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)


# ----------------------------- client ---------------------------------
class _Conn:
    def __init__(self, addr, token, timeout, task_timeout=None):
        self.addr, self.token, self.timeout = addr, token, timeout
        self.task_timeout = task_timeout
        self.sock: socket.socket | None = None

    def connect(self):
        self.close()
        s = socket.create_connection(self.addr, timeout=self.timeout)
        s.sendall(_hello(self.token))
        s.settimeout(self.task_timeout)  # None = wait as long as the task runs
        self.sock = s

    def call(self, task: Task):
        if self.sock is None:
            self.connect()
        _send(self.sock, (task.id, task.fn, task.args), self.token)
        reply = _recv(self.sock, self.token)
        if reply is None:
            raise ConnectionError(f"worker {self.addr} closed the connection")
        return reply

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None


class RemoteScheduler:
    shared_fs = False  # workers may be on other machines: no shared files

    def __init__(
        self,
        workers: list[tuple[str, int]],
        max_retries: int = 2,
        slots_per_worker: int = 2,
        token=None,
        connect_timeout: float = 5.0,
        task_timeout: float | None = None,
    ):
        if not workers:
            raise ValueError("Need at least one worker address")
        self.workers = list(workers)
        self.max_retries = max_retries
        self.slots = max(1, slots_per_worker)
        self.token = _tok(token)
        self.connect_timeout = connect_timeout
        self.task_timeout = task_timeout  # per-call socket timeout (hung-worker guard)
        self.n_workers = len(self.workers) * self.slots
        self.dead_workers: set[tuple[str, int]] = set()

    def run(self, tasks: list[Task]) -> dict[str, TaskResult]:
        q: queue.Queue = queue.Queue()
        for t in tasks:
            q.put(t)
        results: dict[str, TaskResult] = {}
        attempts = {t.id: 0 for t in tasks}
        conn_fail: dict[str, int] = {}
        lock = threading.Lock()
        remaining = [len(tasks)]
        alive = [0]
        done = threading.Event()
        if not tasks:
            return results

        def finish(tid, res):
            with lock:
                results[tid] = res
                remaining[0] -= 1
                if remaining[0] == 0:
                    done.set()

        def requeue_or_fail(t, err):
            with lock:
                attempts[t.id] += 1
                give_up = attempts[t.id] > self.max_retries
            if give_up:
                finish(t.id, TaskResult(t.id, False, error=err))
            else:
                q.put(t)

        def loop(addr):
            conn = _Conn(addr, self.token, self.connect_timeout, self.task_timeout)
            try:
                while not done.is_set():
                    try:
                        t = q.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    try:
                        tid, ok, value, err = conn.call(t)
                    except PermissionError:
                        q.put(t)
                        with lock:
                            self.dead_workers.add(addr)
                        return
                    except (OSError, ConnectionError, EOFError):
                        # in-flight task survives a dead worker, but a task that keeps
                        # killing connections (poison pill / auth failure) must not loop
                        with lock:
                            conn_fail[t.id] = conn_fail.get(t.id, 0) + 1
                            poison = conn_fail[t.id] > self.max_retries + len(self.workers)
                        if poison:
                            finish(
                                t.id,
                                TaskResult(
                                    t.id, False, error="worker connection failed repeatedly"
                                ),
                            )
                        else:
                            q.put(t)
                        conn.close()
                        time.sleep(0.05)
                        try:
                            conn.connect()  # one reconnect attempt
                        except OSError:
                            with lock:
                                self.dead_workers.add(addr)
                            return
                        continue
                    if ok:
                        finish(tid, TaskResult(tid, True, value))
                    else:
                        requeue_or_fail(t, err)
            finally:
                conn.close()
                with lock:
                    alive[0] -= 1
                    last = alive[0] == 0
                if last and not done.is_set():
                    # nobody left to run what is still queued
                    while True:
                        try:
                            t = q.get_nowait()
                        except queue.Empty:
                            break
                        finish(t.id, TaskResult(t.id, False, error="no live workers"))
                    # tasks that were in-flight on the last thread were re-queued above

        threads = []
        for addr in self.workers:
            for _ in range(self.slots):
                with lock:
                    alive[0] += 1
                th = threading.Thread(target=loop, args=(addr,), daemon=True)
                threads.append(th)
                th.start()
        done.wait()
        for th in threads:
            th.join(timeout=1)
        return results

    def shutdown(self):
        pass


# ----------------------------- entrypoint -----------------------------
def _main():
    ap = argparse.ArgumentParser(description="Run a PyFlow TCP worker")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9001)
    ap.add_argument(
        "--procs", type=int, default=0, help="worker processes (0 = run tasks in threads)"
    )
    ap.add_argument("--token", default=None, help="shared secret for HMAC frame auth")
    args = ap.parse_args()
    srv = WorkerServer(args.host, args.port, args.procs, args.token).start()
    print(
        f"[pyflow.worker] listening on {args.host}:{srv.port} "
        f"(procs={args.procs}, auth={'on' if args.token else 'off'})",
        flush=True,
    )
    threading.Event().wait()


if __name__ == "__main__":
    _main()
