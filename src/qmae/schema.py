"""Small, explicit schema checks shared by every pipeline stage.

Each stage calls these on its input and its output. A failed check raises SchemaError with a message
that names the stage, the column, and an example offending value, so a bad file stops the pipeline at
the stage that produced it instead of surfacing later as a strange metric.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Sequence
from pathlib import Path


class SchemaError(ValueError):
    """Raised when a table or record does not match the shape a stage expects."""


def require_file(path: str | Path, stage: str) -> Path:
    path = Path(path)
    if not path.is_file():
        raise SchemaError(f"[{stage}] expected file does not exist: {path}")
    return path


def require_columns(columns: Sequence[str], required: Iterable[str], stage: str) -> None:
    missing = [c for c in required if c not in columns]
    if missing:
        raise SchemaError(f"[{stage}] missing columns {missing}; found {list(columns)}")


def read_csv(path: str | Path, stage: str, required: Iterable[str] = ()) -> list[dict[str, str]]:
    """Read a CSV into a list of dicts and check its header. Empty strings stay empty strings."""
    path = require_file(path, stage)
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise SchemaError(f"[{stage}] {path} has no header row")
        require_columns(reader.fieldnames, required, stage)
        rows = list(reader)
    if not rows:
        raise SchemaError(f"[{stage}] {path} has a header but no rows")
    return rows


def write_csv(path: str | Path, rows: list[dict], columns: Sequence[str]) -> Path:
    """Write rows with a fixed column order. None and NaN are written as empty cells (null)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _cell(row.get(k)) for k in columns})
    return path


def _cell(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def parse_optional_float(text: str, stage: str, context: str) -> float | None:
    """Empty cell means null. Anything else must parse as a number, or the stage fails."""
    if text is None or text.strip() == "":
        return None
    try:
        return float(text)
    except ValueError as exc:
        raise SchemaError(f"[{stage}] non-numeric value {text!r} in {context}") from exc


def require_unique(keys: Iterable[tuple], stage: str, what: str) -> None:
    seen: set[tuple] = set()
    for key in keys:
        if key in seen:
            raise SchemaError(f"[{stage}] duplicate {what}: {key}")
        seen.add(key)
