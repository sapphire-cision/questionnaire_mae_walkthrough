"""Run configuration: one YAML file, typed sections, unknown keys rejected.

Variants are expressed as feature flags in the config (for example `model.use_time_encoding: false`),
so an ablation is a config diff and never a second copy of the model code. `--set section.key=value`
on the command line overrides a single field and is recorded in the run record.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ModelSettings:
    width: int = 64
    n_heads: int = 4
    encoder_layers: int = 2
    decoder_layers: int = 1
    dropout: float = 0.1
    value_encoding: str = "ordinal"  # "ordinal" (thermometer + linear) or "linear"
    use_time_encoding: bool = True
    use_visit_order: bool = True
    time_frequencies: int = 6
    max_visits: int = 8


@dataclass
class MaskSettings:
    random_rate: float = 0.4
    instrument_prob: float = 0.3
    future_prob: float = 0.25


@dataclass
class LossSettings:
    kind: str = "ordinal"  # "ordinal" (cumulative logit) or "mse"


@dataclass
class TrainSettings:
    epochs: int = 40
    batch_participants: int = 32
    lr: float = 4e-3
    weight_decay: float = 0.01
    clip_norm: float = 1.0
    val_mask_seed: int = 101


@dataclass
class SplitSettings:
    train: float = 0.7
    val: float = 0.15
    test: float = 0.15
    hold_out_study: str | None = None


@dataclass
class EvalSettings:
    bootstrap: int = 300
    random_hide_rate: float = 0.2
    ridge_alpha: float = 3.0
    low_rank: int = 4
    eval_seed: int = 11


@dataclass
class RunConfig:
    run_label: str = "default"
    seed: int = 7
    model: ModelSettings = field(default_factory=ModelSettings)
    masking: MaskSettings = field(default_factory=MaskSettings)
    loss: LossSettings = field(default_factory=LossSettings)
    train: TrainSettings = field(default_factory=TrainSettings)
    split: SplitSettings = field(default_factory=SplitSettings)
    eval: EvalSettings = field(default_factory=EvalSettings)

    def validate(self) -> None:
        if self.model.value_encoding not in {"ordinal", "linear"}:
            raise ValueError(
                f"model.value_encoding must be ordinal or linear, got {self.model.value_encoding!r}"
            )
        if self.loss.kind not in {"ordinal", "mse"}:
            raise ValueError(f"loss.kind must be ordinal or mse, got {self.loss.kind!r}")
        if self.model.width % self.model.n_heads:
            raise ValueError("model.width must be divisible by model.n_heads")
        total = self.split.train + self.split.val + self.split.test
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"split fractions must sum to 1, got {total}")
        for name in ("random_rate", "instrument_prob", "future_prob"):
            if not 0.0 <= getattr(self.masking, name) <= 1.0:
                raise ValueError(f"masking.{name} must be in [0, 1]")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _build(cls, data: dict, where: str):
    if not isinstance(data, dict):
        raise ValueError(f"{where} must be a mapping")
    allowed = {f.name for f in dataclasses.fields(cls)}
    extra = sorted(set(data) - allowed)
    if extra:
        raise ValueError(f"unknown config keys in {where}: {extra}")
    kwargs = {}
    for name, value in data.items():
        sub = _SECTIONS.get(name) if cls is RunConfig else None
        kwargs[name] = _build(sub, value, f"{where}.{name}") if sub else value
    return cls(**kwargs)


_SECTIONS = {
    "model": ModelSettings,
    "masking": MaskSettings,
    "loss": LossSettings,
    "train": TrainSettings,
    "split": SplitSettings,
    "eval": EvalSettings,
}


def _coerce(text: str):
    return yaml.safe_load(text)


def read_config(path: str | Path | None, overrides: list[str] | None = None) -> RunConfig:
    data: dict = {}
    if path is not None:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"config not found: {path}")
        data = yaml.safe_load(path.read_text()) or {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like section.key=value, got {item!r}")
        key, text = item.split("=", 1)
        parts = key.split(".")
        target = data
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = _coerce(text)
    return config_from_dict(data)


def config_from_dict(data: dict) -> RunConfig:
    config = _build(RunConfig, data, "config")
    config.validate()
    return config
