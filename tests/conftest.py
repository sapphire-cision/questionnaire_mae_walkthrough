from __future__ import annotations

import pytest

from qmae.harmonize import harmonize, load_canonical
from qmae.registry import build_registry, write_registry
from qmae.settings import read_config
from qmae.synth import generate


@pytest.fixture(scope="session")
def small_data(tmp_path_factory):
    """A small synthetic dataset, generated and harmonized once per test session."""
    root = tmp_path_factory.mktemp("qmae")
    raw, data = root / "raw", root / "harmonized"
    generate(raw, seed=3, size_scale=0.2)
    out = harmonize(raw, data)
    rows = load_canonical(out["table"])
    registry = build_registry(rows)
    write_registry(registry, data / "registry.json", out["table"])
    return {"root": root, "raw": raw, "data": data, "rows": rows, "registry": registry}


@pytest.fixture
def tiny_config():
    return read_config(
        None,
        [
            "model.width=16",
            "model.n_heads=2",
            "model.encoder_layers=1",
            "model.decoder_layers=1",
            "model.dropout=0.0",
            "train.epochs=2",
            "train.batch_participants=16",
            "eval.bootstrap=20",
        ],
    )
