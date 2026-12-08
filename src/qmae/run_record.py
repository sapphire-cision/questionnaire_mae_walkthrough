"""The run record: one JSON file per training run that makes the run reproducible and traceable.

It stores the full resolved config, the overrides used, the seed, the git hash of the code (and
whether the tree had uncommitted changes), library versions, the sha256 of the data files read, the
per-epoch history, and the selected epoch. Evaluation appends its results to the same folder.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import torch

from qmae.provenance import code_version, sha256_of, utc_timestamp
from qmae.settings import RunConfig


def new_record(config: RunConfig, overrides: list[str], data_files: list[Path]) -> dict:
    return {
        "run_label": config.run_label,
        "started_utc": utc_timestamp(),
        "code": code_version(),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "seed": config.seed,
        "overrides": overrides,
        "config": config.to_dict(),
        "data": [{"file": p.name, "sha256": sha256_of(p)} for p in data_files],
        "history": [],
        "selected_epoch": None,
        "synthetic_data_only": True,
    }


def write_record(record: dict, run_folder: Path) -> Path:
    path = run_folder / "run_record.json"
    path.write_text(json.dumps(record, indent=1) + "\n")
    return path


def read_record(run_folder: str | Path) -> dict:
    path = Path(run_folder) / "run_record.json"
    if not path.is_file():
        raise FileNotFoundError(f"no run record in {run_folder}")
    return json.loads(path.read_text())
