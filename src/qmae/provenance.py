"""Provenance sidecars for derived artifacts.

Every file a stage writes gets a neighbour `<file>.provenance.json` that answers three questions:
where did this come from (input files and their sha256), which code made it (git hash and whether
the tree was dirty), and what was assumed along the way (a short list of plain-language notes).
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

SIDECAR_SUFFIX = ".provenance.json"


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_timestamp() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def code_version() -> dict:
    """Git hash of the code that is running. Outside a git checkout this is recorded as null."""
    here = Path(__file__).resolve().parent
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=here,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return {"git_hash": None, "dirty": None}
    return {"git_hash": head, "dirty": dirty}


def stamp(
    artifact: str | Path,
    stage: str,
    inputs: list[str | Path],
    assumptions: list[str],
    extra: dict | None = None,
) -> Path:
    """Write the provenance sidecar for `artifact`. The artifact must already exist."""
    artifact = Path(artifact)
    if not artifact.is_file():
        raise FileNotFoundError(f"cannot stamp provenance for a missing artifact: {artifact}")
    for path in inputs:
        if not Path(path).is_file():
            raise FileNotFoundError(f"provenance input does not exist: {path}")
    record = {
        "artifact": artifact.name,
        "artifact_sha256": sha256_of(artifact),
        "stage": stage,
        "created_utc": utc_timestamp(),
        "code": code_version(),
        "python": platform.python_version(),
        "inputs": [{"file": Path(p).name, "sha256": sha256_of(p)} for p in inputs],
        "assumptions": assumptions,
        "extra": extra or {},
    }
    sidecar = artifact.with_name(artifact.name + SIDECAR_SUFFIX)
    sidecar.write_text(json.dumps(record, indent=2, sort_keys=False) + "\n")
    return sidecar


def check_stamp(artifact: str | Path) -> dict:
    """Load a sidecar and confirm the artifact has not changed since it was stamped."""
    artifact = Path(artifact)
    sidecar = artifact.with_name(artifact.name + SIDECAR_SUFFIX)
    if not sidecar.is_file():
        raise FileNotFoundError(f"no provenance sidecar for {artifact}")
    record = json.loads(sidecar.read_text())
    if record["artifact_sha256"] != sha256_of(artifact):
        raise ValueError(f"{artifact} changed after its provenance was stamped")
    return record
