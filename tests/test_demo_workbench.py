from __future__ import annotations

import csv
import io

import pytest

from demo.workbench import validate_csv_bytes


def make_csv(rows, header=("region", "amount")):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def test_validation_reports_schema_missing_and_duplicates():
    result = validate_csv_bytes(make_csv([("north", "10"), ("south", ""), ("north", "10")]))
    assert result["row_count"] == 3
    assert result["duplicate_rows"] == 1
    assert result["missing_cells"] == 1
    assert result["schema"][1]["inferred_type"] == "int"


def test_validation_rejects_duplicate_headers():
    with pytest.raises(ValueError, match="Duplicate column"):
        validate_csv_bytes(make_csv([("a", "1")], header=("x", "x")))


def test_validation_rejects_ragged_rows():
    with pytest.raises(ValueError, match="expected 2 fields"):
        validate_csv_bytes(b"region,amount\nnorth,1,extra\n")


def test_validation_rejects_invalid_utf8():
    with pytest.raises(ValueError, match="UTF-8"):
        validate_csv_bytes(b"region,amount\n\xff,1")


def test_validation_rejects_empty_and_oversized_uploads():
    with pytest.raises(ValueError, match="empty"):
        validate_csv_bytes(b"")
    with pytest.raises(ValueError, match="5 MiB"):
        validate_csv_bytes(b"x" * (5 * 1024 * 1024 + 1))


def test_validation_supports_quoted_newlines():
    result = validate_csv_bytes(b'name,amount\n"north\nwest",12\n')
    assert result["row_count"] == 1
    assert result["preview"][0]["name"] == "north\nwest"
