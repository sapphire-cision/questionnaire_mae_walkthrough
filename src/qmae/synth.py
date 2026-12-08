"""Synthetic multi-study questionnaire data with known ground truth.

Generative story, kept deliberately simple so evaluation can check against the truth:

1. Each participant has three latent symptom factors (low_mood, worry, fatigue) at baseline, drawn
   from a correlated Gaussian whose mean depends on the study (studies recruit different samples).
2. The factors drift over time: a per-person linear slope plus visit-to-visit noise.
3. Each item loads on one factor. A continuous response is cut into the item's ordinal levels.
4. Reverse-keyed items are stored flipped, as a real form would store them.
5. Each invented study administers its own subset of instruments on its own visit schedule, with its
   own column names, missing-value codes, attrition, item-level missingness, and (in two studies)
   a small rate of out-of-range entry errors that harmonization must catch.

Two studies label visits by order only (`visit_k`, `wave_k`). They still have true visit times in the
ground-truth file, but those times never reach the raw tables, matching what a real export provides.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from qmae.catalog import INSTRUMENTS, InstrumentSpec
from qmae.provenance import stamp
from qmae.schema import write_csv

FACTORS = ("low_mood", "worry", "fatigue")
ABBREVIATIONS = {
    "mood_scale_a": "ma",
    "anxiety_scale_b": "ab",
    "wellbeing_scale_c": "wc",
    "energy_scale_d": "ed",
    "stress_scale_e": "se",
}

# (factor index, loading sign) per item; loading magnitudes are drawn per dataset.
ITEM_FACTORS: dict[str, list[tuple[int, float]]] = {
    "mood_scale_a": [(0, 1), (0, 1), (2, 1), (2, 1), (0, 1), (0, 1), (0, 1), (0, 1), (1, 1)],
    "anxiety_scale_b": [(1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (0, 1), (1, 1)],
    "wellbeing_scale_c": [(0, 1), (0, 1), (1, 1), (0, 1), (2, 1), (1, 1), (0, 1), (2, 1)],
    "energy_scale_d": [(2, 1), (2, 1), (2, 1), (0, 1), (2, 1), (2, 1)],
    "stress_scale_e": [(1, 1), (1, 1), (1, 1), (0, 1), (0, 1)],
}


@dataclass(frozen=True)
class StudyDesign:
    name: str
    n_participants: int
    instruments: tuple[str, ...]
    labels: tuple[str, ...]
    true_days: tuple[float, ...]  # ground truth only; ordinal-only studies hide these from raw data
    column_style: str  # "short", "long", or "upper"
    id_column: str
    session_column: str
    missing_code: int | None
    latent_shift: tuple[float, float, float]
    item_missing_rate: float
    attend_prob: float
    entry_error_rate: float = 0.0
    severity_skips: str | None = None  # instrument skipped more often when its factor is high
    notes: list[str] = field(default_factory=list)


STUDIES: tuple[StudyDesign, ...] = (
    StudyDesign(
        "study_a",
        200,
        ("mood_scale_a", "anxiety_scale_b"),
        ("baseline", "week_2", "week_4", "week_8", "week_12"),
        (0, 14, 28, 56, 84),
        "short",
        "subject_id",
        "visit",
        None,
        (0.3, 0.2, 0.0),
        0.03,
        0.85,
    ),
    StudyDesign(
        "study_b",
        170,
        ("mood_scale_a", "wellbeing_scale_c", "stress_scale_e"),
        ("month_0", "month_3", "month_6", "month_12"),
        (0, 90, 180, 360),
        "long",
        "pid",
        "timepoint",
        -9,
        (0.0, 0.0, 0.2),
        0.06,
        0.8,
        entry_error_rate=0.004,
    ),
    StudyDesign(
        "study_c",
        150,
        ("anxiety_scale_b", "energy_scale_d"),
        ("visit_1", "visit_2", "visit_3"),
        (0, 45, 120),
        "upper",
        "participant",
        "session",
        -1,
        (0.0, 0.6, 0.3),
        0.04,
        0.85,
    ),
    StudyDesign(
        "study_d",
        150,
        ("mood_scale_a", "anxiety_scale_b", "wellbeing_scale_c", "energy_scale_d"),
        ("day_0", "day_14", "day_45", "day_90", "day_180", "day_365"),
        (0, 14, 45, 90, 180, 365),
        "long",
        "record",
        "event",
        None,
        (0.9, 0.7, 0.5),
        0.05,
        0.8,
        severity_skips="anxiety_scale_b",
    ),
    StudyDesign(
        "study_e",
        130,
        ("wellbeing_scale_c", "energy_scale_d", "stress_scale_e", "mood_scale_a"),
        ("wave_1", "wave_2", "wave_3", "wave_10"),
        (0, 60, 150, 400),
        "upper",
        "id",
        "wave",
        -99,
        (-0.2, 0.1, 0.0),
        0.05,
        0.75,
        entry_error_rate=0.004,
    ),
)


def raw_column(style: str, instrument: str, number: int) -> str:
    abbr = ABBREVIATIONS[instrument]
    if style == "short":
        return f"{abbr}{number}"
    if style == "long":
        return f"{instrument}_item{number}"
    if style == "upper":
        return f"{abbr.upper()}_Q{number:02d}"
    raise ValueError(f"unknown column style {style!r}")


def _ordinal(y_star: np.ndarray, spec: InstrumentSpec) -> np.ndarray:
    cuts = np.linspace(-1.0, 1.6, spec.n_levels - 1)
    return spec.low + np.searchsorted(cuts, y_star)


def generate(dest: str | Path, seed: int = 0, size_scale: float = 1.0) -> dict[str, Path]:
    """Write raw per-study tables, per-study codebooks, and a ground-truth latent table."""
    if size_scale <= 0:
        raise ValueError("size_scale must be positive")
    rng = np.random.default_rng(seed)
    dest = Path(dest)
    loadings = {
        name: rng.uniform(0.7, 1.3, size=spec.item_count) for name, spec in INSTRUMENTS.items()
    }
    intercepts = {
        name: rng.normal(0.0, 0.3, size=spec.item_count) for name, spec in INSTRUMENTS.items()
    }
    corr = np.array([[1.0, 0.5, 0.4], [0.5, 1.0, 0.3], [0.4, 0.3, 1.0]])
    chol = np.linalg.cholesky(corr)
    truth_rows: list[dict] = []
    written: dict[str, Path] = {}

    for study in STUDIES:
        n = max(4, int(round(study.n_participants * size_scale)))
        columns = [study.id_column, study.session_column]
        column_map: dict[str, str] = {}
        for inst in study.instruments:
            for k in range(1, INSTRUMENTS[inst].item_count + 1):
                col = raw_column(study.column_style, inst, k)
                columns.append(col)
                column_map[col] = f"{inst}.q{k:02d}"
        rows: list[dict] = []
        for p in range(1, n + 1):
            raw_id = f"{p:04d}"  # the same raw ids are reused in every study, on purpose
            z0 = np.array(study.latent_shift) + chol @ rng.normal(size=3)
            slope = rng.normal(-0.4, 0.5, size=3)  # per year
            for v, (label, days) in enumerate(zip(study.labels, study.true_days, strict=True)):
                if v > 0 and rng.random() > study.attend_prob:
                    continue
                z = z0 + slope * days / 365.0 + rng.normal(0, 0.25, size=3)
                truth_rows.append(
                    {
                        "study": study.name,
                        "raw_id": raw_id,
                        "session": label,
                        "true_days": days,
                        **{f: round(float(z[i]), 5) for i, f in enumerate(FACTORS)},
                    }
                )
                row: dict = {study.id_column: raw_id, study.session_column: label}
                given = [inst for inst in study.instruments if rng.random() > 0.08] or [
                    study.instruments[0]
                ]
                if study.severity_skips in given and z[1] > 1.0 and rng.random() < 0.5:
                    given.remove(study.severity_skips)
                for inst in study.instruments:
                    spec = INSTRUMENTS[inst]
                    if inst not in given:
                        continue  # not administered at this visit: cells left blank
                    f_idx = np.array([f for f, _ in ITEM_FACTORS[inst]])
                    y_star = (
                        loadings[inst] * z[f_idx]
                        + intercepts[inst]
                        + rng.normal(0, 0.6, size=spec.item_count)
                    )
                    values = _ordinal(y_star, spec)
                    for k in range(1, spec.item_count + 1):
                        value = int(values[k - 1])
                        if k in spec.reverse_keyed:
                            value = spec.low + spec.high - value
                        if rng.random() < study.item_missing_rate:
                            value = study.missing_code  # None means a blank cell
                        elif rng.random() < study.entry_error_rate:
                            value = spec.high + 1 + int(rng.integers(0, 3))
                        row[raw_column(study.column_style, inst, k)] = value
                rows.append(row)
        study_dir = dest / study.name
        table = write_csv(study_dir / "responses.csv", rows, columns)
        codebook = {
            "study": study.name,
            "id_column": study.id_column,
            "session_column": study.session_column,
            "missing_codes": [] if study.missing_code is None else [study.missing_code],
            "columns": column_map,
        }
        book = study_dir / "codebook.yaml"
        book.write_text(yaml.safe_dump(codebook, sort_keys=False))
        for path in (table, book):
            stamp(path, "make-data", [], [f"synthetic, seed={seed}, size_scale={size_scale}"])
        written[study.name] = table

    truth = write_csv(
        dest / "_truth" / "latents.csv",
        truth_rows,
        ["study", "raw_id", "session", "true_days", *FACTORS],
    )
    stamp(truth, "make-data", [], ["ground truth for evaluation only; never a model input"])
    written["_truth"] = truth
    return written
