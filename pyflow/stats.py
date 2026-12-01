"""Memory-light distinct-value estimators used by preflight and DataFrame.stats()."""

from __future__ import annotations

import hashlib
import math
import struct
from collections import Counter


def gee_ndv(sample_values, total_rows: int) -> tuple[int, float, int]:
    """Estimate distinct values and return the GEE lower, point, and upper values.

    The point estimate follows Charikar et al. (PODS 2000) and Deolalikar &
    Laffitte (arXiv:1612.00476, Eq. 9). Its bounds are sampling bounds, not
    deterministic guarantees for an arbitrary finite sample. A singleton may
    represent between one and ``total_rows / sample_rows`` population classes.
    """
    if isinstance(total_rows, bool) or not isinstance(total_rows, int) or total_rows < 0:
        raise ValueError("total_rows must be a non-negative integer")

    frequencies = Counter(sample_values)
    sample_rows = sum(frequencies.values())
    if sample_rows > total_rows:
        raise ValueError("sample contains more rows than total_rows")
    if not sample_rows:
        return 0, 0.0, total_rows

    distinct = len(frequencies)
    singletons = sum(count == 1 for count in frequencies.values())
    repeated_distinct = distinct - singletons
    expansion = total_rows / sample_rows
    point = math.sqrt(expansion) * singletons + repeated_distinct
    high = min(total_rows, math.ceil(expansion * singletons + repeated_distinct))
    return distinct, point, high


class HyperLogLog:
    """HyperLogLog sketch using stable 64-bit BLAKE2 hashes and small-range correction."""

    def __init__(self, precision: int = 12):
        if (
            isinstance(precision, bool)
            or not isinstance(precision, int)
            or not 4 <= precision <= 16
        ):
            raise ValueError("precision must be an integer between 4 and 16")
        self.precision = precision
        self.register_count = 1 << precision
        self.registers = bytearray(self.register_count)

    @staticmethod
    def _encode(value) -> bytes:
        if value is None:
            return b""
        if isinstance(value, bool):
            return b"b1" if value else b"b0"
        if isinstance(value, int):
            return b"i" + str(value).encode("ascii")
        if isinstance(value, float):
            normalized = 0.0 if value == 0.0 else value
            return b"f" + struct.pack(">d", normalized)
        if isinstance(value, str):
            return b"s" + value.encode("utf-8")
        if isinstance(value, bytes):
            return b"y" + value
        if isinstance(value, tuple):
            fields = [HyperLogLog._encode(item) for item in value]
            return b"t" + b"".join(len(field).to_bytes(4, "big") + field for field in fields)
        raise TypeError(
            "HyperLogLog supports only None, booleans, numbers, strings, bytes, and tuples"
        )

    def add(self, value) -> None:
        """Add a scalar key; NULL-like None values are ignored, like COUNT(DISTINCT)."""
        if value is None:
            return
        digest = hashlib.blake2b(self._encode(value), digest_size=8).digest()
        hashed = int.from_bytes(digest, "big")
        index = hashed >> (64 - self.precision)
        remainder_bits = 64 - self.precision
        remainder = hashed & ((1 << remainder_bits) - 1)
        rank = remainder_bits - remainder.bit_length() + 1
        self.registers[index] = max(self.registers[index], rank)

    def merge(self, other: "HyperLogLog") -> None:
        if not isinstance(other, HyperLogLog) or other.precision != self.precision:
            raise ValueError("can only merge HyperLogLog sketches with matching precision")
        for index, value in enumerate(other.registers):
            self.registers[index] = max(self.registers[index], value)

    def estimate(self) -> float:
        """Return the floating-point cardinality estimate."""
        m = self.register_count
        if m == 16:
            alpha = 0.673
        elif m == 32:
            alpha = 0.697
        elif m == 64:
            alpha = 0.709
        else:
            alpha = 0.7213 / (1.0 + 1.079 / m)

        harmonic_sum = sum(2.0**-register for register in self.registers)
        raw = alpha * m * m / harmonic_sum
        empty = self.registers.count(0)
        if raw <= 2.5 * m and empty:
            return m * math.log(m / empty)
        if raw > (1 << 64) / 30:
            raw = -(1 << 64) * math.log1p(-raw / (1 << 64))
        return raw

    def count(self) -> int:
        """Return the rounded cardinality estimate."""
        return int(round(self.estimate()))
