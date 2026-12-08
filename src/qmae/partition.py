"""Participant-level splits.

Every visit belonging to a participant lands in the same split. If someone's week-2 answers were in
training and their week-12 answers in test, the model could score well by recognising that person,
which says nothing about new participants. Studies are split one at a time with the same fractions.
The permutation for a study depends only on the run seed and a hash of the study's name (see
`keyed_rng`), so every study is represented in train, val, and test, and including an extra study
leaves the assignments of the existing ones exactly as they were.

With `hold_out_study`, that whole study is set aside as `held_out_study` and never trained on: the
leave-one-study-out check.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from qmae.settings import SplitSettings
from qmae.timeline import label_sort_key

SPLIT_NAMES = ("train", "val", "test", "held_out_study")


def keyed_rng(seed: int, *keys: object) -> np.random.Generator:
    """A generator that depends only on the seed and the given keys, never on call order."""
    digest = hashlib.sha256("|".join(str(k) for k in keys).encode()).digest()
    return np.random.default_rng(
        np.random.SeedSequence([seed, int.from_bytes(digest[:8], "little")])
    )


class SplitLeakError(AssertionError):
    """Raised when a participant appears in more than one split."""


def assign_splits(
    participant_study: dict[str, str], settings: SplitSettings, seed: int
) -> dict[str, str]:
    studies = defaultdict(list)
    for participant, study in participant_study.items():
        studies[study].append(participant)
    if settings.hold_out_study is not None and settings.hold_out_study not in studies:
        raise ValueError(f"hold_out_study {settings.hold_out_study!r} is not in the data")
    out: dict[str, str] = {}
    for study in sorted(studies, key=label_sort_key):
        people = sorted(studies[study], key=label_sort_key)
        if study == settings.hold_out_study:
            out.update({p: "held_out_study" for p in people})
            continue
        order = keyed_rng(seed, "split", study).permutation(len(people))
        train_count = int(round(settings.train * len(people)))
        val_count = int(round(settings.val * len(people)))
        for rank, idx in enumerate(order):
            split = (
                "train"
                if rank < train_count
                else "val"
                if rank < train_count + val_count
                else "test"
            )
            out[people[idx]] = split
    return out


def assert_disjoint(groups: dict[str, list[str]]) -> None:
    """Fail if any participant is listed under two split names."""
    seen: dict[str, str] = {}
    for name, people in groups.items():
        for p in people:
            if p in seen and seen[p] != name:
                raise SplitLeakError(f"participant {p} is in both {seen[p]} and {name}")
            seen[p] = name


def groups_of(assignment: dict[str, str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
    for p, name in assignment.items():
        if name not in groups:
            raise ValueError(f"unknown split name {name!r}")
        groups[name].append(p)
    return groups


def write_splits(assignment: dict[str, str], path: str | Path) -> Path:
    assert_disjoint(groups_of(assignment))
    path = Path(path)
    ordered = {p: assignment[p] for p in sorted(assignment, key=label_sort_key)}
    path.write_text(json.dumps(ordered, indent=1) + "\n")
    return path


def read_splits(path: str | Path) -> dict[str, str]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"split file not found: {path}")
    assignment = json.loads(path.read_text())
    assert_disjoint(groups_of(assignment))
    return assignment
