"""Raw per-study tables to one long canonical table.

Output columns: participant, study, session, visit_order, days_from_baseline, item, value.

Rules, each guarding against a specific failure:

* participant keys are `study:raw_id`: the same raw id can belong to different people in different
  studies, and keying on it alone would fuse them;
* a study's missing-value codes (-9, -99, ...) become null, so a code is never averaged as a score;
* values outside the instrument's range become null and are listed in the audit, never clipped,
  because a clipped entry error looks like a real extreme answer;
* reverse-keyed items are flipped with `low + high - value`, nulls stay null;
* items of an instrument not administered at a visit are absent; items of an administered instrument
  that were skipped are present with a null value. Nothing is imputed here;
* session labels go through `timeline.build_timeline`, which yields order always and days from
  baseline only when the label scheme states a duration.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import yaml

from qmae.catalog import INSTRUMENTS, instrument_of
from qmae.provenance import stamp
from qmae.schema import SchemaError, read_csv, require_unique, write_csv
from qmae.timeline import build_timeline, label_sort_key

STAGE = "harmonize"
CANONICAL_COLUMNS = (
    "participant",
    "study",
    "session",
    "visit_order",
    "days_from_baseline",
    "item",
    "value",
)
CODEBOOK_KEYS = {"study", "id_column", "session_column", "missing_codes", "columns"}
MAX_AUDIT_EXAMPLES = 5


def load_codebook(path: Path) -> dict:
    book = yaml.safe_load(path.read_text())
    if not isinstance(book, dict) or set(book) != CODEBOOK_KEYS:
        raise SchemaError(
            f"[{STAGE}] codebook {path} must have exactly the keys {sorted(CODEBOOK_KEYS)}"
        )
    for raw_col, item in book["columns"].items():
        spec = instrument_of(item)
        number = int(item.rsplit(".q", 1)[1])
        if not 1 <= number <= spec.item_count:
            raise SchemaError(f"[{STAGE}] {path}: column {raw_col} maps to nonexistent item {item}")
    return book


def harmonize_study(study_dir: Path) -> tuple[list[dict], dict]:
    book = load_codebook(study_dir / "codebook.yaml")
    study = book["study"]
    if study != study_dir.name:
        raise SchemaError(
            f"[{STAGE}] codebook study {study!r} does not match folder {study_dir.name}"
        )
    raw = read_csv(
        study_dir / "responses.csv",
        STAGE,
        [book["id_column"], book["session_column"], *book["columns"]],
    )
    missing_codes = {float(c) for c in book["missing_codes"]}
    require_unique(
        ((r[book["id_column"]], r[book["session_column"]]) for r in raw), STAGE, f"{study} visit"
    )
    timeline = build_timeline(r[book["session_column"]] for r in raw)
    audit = {
        "visits": len(raw),
        "cells_kept": 0,
        "cells_null": 0,
        "missing_code_cells": 0,
        "out_of_range_cells": 0,
        "out_of_range_examples": [],
        "time_scheme": "days" if next(iter(timeline.values())).days is not None else "order_only",
    }
    by_instrument: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for raw_col, item in book["columns"].items():
        by_instrument[instrument_of(item).name].append((raw_col, item))

    out: list[dict] = []
    for r in raw:
        participant = f"{study}:{r[book['id_column']]}"
        label = r[book["session_column"]]
        t = timeline[label]
        for inst, cols in by_instrument.items():
            spec = INSTRUMENTS[inst]
            cells = [(item, r[raw_col].strip()) for raw_col, item in cols]
            if all(text == "" for _, text in cells):
                continue  # instrument not administered at this visit
            for item, text in cells:
                value = _clean_value(text, spec, missing_codes, audit, (participant, label, item))
                if value is not None and int(item.rsplit(".q", 1)[1]) in spec.reverse_keyed:
                    value = spec.low + spec.high - value
                audit["cells_kept" if value is not None else "cells_null"] += 1
                out.append(
                    {
                        "participant": participant,
                        "study": study,
                        "session": label,
                        "visit_order": t.order,
                        "days_from_baseline": t.days,
                        "item": item,
                        "value": value,
                    }
                )
    return out, audit


def _clean_value(text, spec, missing_codes, audit, where) -> int | None:
    if text == "":
        return None
    try:
        number = float(text)
    except ValueError as exc:
        raise SchemaError(f"[{STAGE}] non-numeric response {text!r} at {where}") from exc
    if number in missing_codes:
        audit["missing_code_cells"] += 1
        return None
    if number != int(number) or not spec.low <= number <= spec.high:
        audit["out_of_range_cells"] += 1
        if len(audit["out_of_range_examples"]) < MAX_AUDIT_EXAMPLES:
            audit["out_of_range_examples"].append(
                {
                    "item": where[2],
                    "session": where[1],
                    "raw_value": text,
                    "allowed": [spec.low, spec.high],
                }
            )
        return None
    return int(number)


def validate_canonical(rows: list[dict]) -> None:
    """Post-condition of harmonization: in-range or null values, unique cells, consistent time."""
    if not rows:
        raise SchemaError(f"[{STAGE}] canonical table is empty")
    for row in rows:
        if set(row) != set(CANONICAL_COLUMNS):
            raise SchemaError(f"[{STAGE}] canonical row has columns {sorted(row)}")
        spec = instrument_of(row["item"])
        v = row["value"]
        if v is not None and not spec.low <= v <= spec.high:
            raise SchemaError(
                f"[{STAGE}] value {v} outside [{spec.low}, {spec.high}] for {row['item']}"
            )
    require_unique(((r["participant"], r["session"], r["item"]) for r in rows), STAGE, "cell")
    times: dict[tuple[str, str], object] = {}
    for r in rows:
        key = (r["study"], r["session"])
        if times.setdefault(key, r["days_from_baseline"]) != r["days_from_baseline"]:
            raise SchemaError(f"[{STAGE}] session {key} has more than one time value")


def harmonize(raw_dir: str | Path, dest: str | Path) -> dict[str, Path]:
    raw_dir, dest = Path(raw_dir), Path(dest)
    study_dirs = sorted(
        (p for p in raw_dir.iterdir() if p.is_dir() and not p.name.startswith("_")),
        key=lambda p: label_sort_key(p.name),
    )
    if not study_dirs:
        raise SchemaError(f"[{STAGE}] no study folders under {raw_dir}")
    rows: list[dict] = []
    audit: dict[str, dict] = {}
    for study_dir in study_dirs:
        rows_of_study, audit[study_dir.name] = harmonize_study(study_dir)
        rows.extend(rows_of_study)
    validate_canonical(rows)
    rows.sort(
        key=lambda r: (
            label_sort_key(r["participant"]),
            r["visit_order"],
            label_sort_key(r["item"]),
        )
    )
    inputs = [p for d in study_dirs for p in (d / "responses.csv", d / "codebook.yaml")]
    table = write_csv(dest / "responses_long.csv", rows, CANONICAL_COLUMNS)
    stamp(
        table,
        STAGE,
        inputs,
        [
            "participant key = study:raw_id",
            "missing codes and out-of-range values set to null, never clipped or imputed",
            "reverse-keyed items flipped as low + high - value",
            "days_from_baseline is null when session labels give order only",
        ],
    )
    audit_path = dest / "audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    stamp(audit_path, STAGE, inputs, ["range and missing-code audit of the raw tables"])
    return {"table": table, "audit": audit_path}


def load_canonical(path: str | Path) -> list[dict]:
    """Read the canonical table back with typed values; empty cells become None."""
    raw = read_csv(path, "load-canonical", CANONICAL_COLUMNS)
    rows = []
    for r in raw:
        rows.append(
            {
                "participant": r["participant"],
                "study": r["study"],
                "session": r["session"],
                "visit_order": int(r["visit_order"]),
                "days_from_baseline": float(r["days_from_baseline"])
                if r["days_from_baseline"]
                else None,
                "item": r["item"],
                "value": int(r["value"]) if r["value"] != "" else None,
            }
        )
    validate_canonical(rows)
    return rows
