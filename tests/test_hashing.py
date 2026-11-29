import os
import subprocess
import sys

from pyflow.hashing import stable_hash, stable_hash1

CODE = ("from pyflow.hashing import stable_hash;"
        "print([stable_hash(k) for k in [('alice',),('bob',1),(None,),(3,),(2.5,'x'),('',)]])")


def test_hash_identical_across_processes_and_seeds():
    outs = set()
    for seed in ("0", "1", "12345", "random"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=os.getcwd())
        outs.add(subprocess.check_output([sys.executable, "-c", CODE], env=env, text=True))
    assert len(outs) == 1, "stable_hash must not depend on PYTHONHASHSEED"


def test_builtin_hash_would_differ():
    """Documents why stable_hash exists: str hash() differs between processes."""
    code = "print(hash('alice'))"
    a = subprocess.check_output([sys.executable, "-c", code], text=True,
                                env=dict(os.environ, PYTHONHASHSEED="1"))
    b = subprocess.check_output([sys.executable, "-c", code], text=True,
                                env=dict(os.environ, PYTHONHASHSEED="2"))
    assert a != b


def test_numeric_equality_matches_hash_equality():
    assert stable_hash1(1) == stable_hash1(1.0) == stable_hash1(True)
    assert stable_hash((7,)) == stable_hash1(7)


def test_distribution_is_reasonable():
    nb = 16
    counts = [0] * nb
    for i in range(20000):
        counts[stable_hash((f"user{i}",)) % nb] += 1
    assert max(counts) < 1.3 * (20000 / nb) and min(counts) > 0.7 * (20000 / nb)
    counts = [0] * nb
    for i in range(20000):
        counts[stable_hash((i,)) % nb] += 1
    assert max(counts) < 1.2 * (20000 / nb)
