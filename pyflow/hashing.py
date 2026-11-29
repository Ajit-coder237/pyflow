"""Process-stable hashing.

Python randomises hash() of str/bytes per process (PYTHONHASHSEED), so two worker
processes would send the same key to different shuffle buckets. Any hash that
decides *where data goes* must therefore be deterministic across processes and
machines. Numbers keep Python's value-based hash so that 1 and 1.0 (which compare
equal) land in the same bucket, matching join/group equality semantics.
"""
from __future__ import annotations
import zlib

_NONE = 0x9E3779B1
_MASK = 0xFFFFFFFFFFFF


def stable_hash1(v) -> int:
    """Hash of a single key value. Equals stable_hash((v,))."""
    if isinstance(v, str):
        return zlib.crc32(v.encode("utf-8", "surrogatepass"))
    if v is None:
        return _NONE
    if isinstance(v, (int, float)):          # bool is an int subclass
        return hash(v) & 0xFFFFFFFF          # numeric hash is not randomised
    if isinstance(v, bytes):
        return zlib.crc32(v)
    return zlib.crc32(repr(v).encode("utf-8", "surrogatepass"))


def stable_hash(key: tuple) -> int:
    """Deterministic hash of a key tuple (group-by / join keys)."""
    if len(key) == 1:
        return stable_hash1(key[0])
    h = 0x345678
    for v in key:
        h = ((h * 1000003) ^ stable_hash1(v)) & _MASK
    return h
