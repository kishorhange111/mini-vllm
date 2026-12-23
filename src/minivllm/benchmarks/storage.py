"""Results as JSON lines, one row per run, so an interrupted benchmark can resume."""

from __future__ import annotations

import gzip
import json
from pathlib import Path


def read_rows(path: Path) -> list[dict]:
    """Rows of ``path``, or of its gzipped copy. A line cut off by a crash is skipped."""
    zipped = path.with_name(path.name + ".gz")
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
    elif zipped.exists():
        lines = gzip.decompress(zipped.read_bytes()).decode("utf-8").splitlines()
    else:
        return []
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"{path}: skipping an incomplete row")
    return rows


def write_rows(path: Path, rows: list[dict]):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def append_row(path: Path, row: dict):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
