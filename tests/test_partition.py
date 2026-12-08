import pytest

from qmae.partition import (
    SplitLeakError,
    assert_disjoint,
    assign_splits,
)
from qmae.settings import SplitSettings


def _people(studies):
    return {f"{s}:{i:04d}": s for s, n in studies.items() for i in range(1, n + 1)}


def test_every_participant_gets_exactly_one_split_per_study():
    people = _people({"study_a": 40, "study_b": 25})
    out = assign_splits(people, SplitSettings(), seed=1)
    assert set(out) == set(people)
    for study in ("study_a", "study_b"):
        names = {out[p] for p, s in people.items() if s == study}
        assert names == {"train", "val", "test"}


def test_including_an_extra_study_leaves_existing_assignments_unchanged():
    a = assign_splits(_people({"study_a": 40}), SplitSettings(), seed=1)
    b = assign_splits(_people({"study_a": 40, "study_z": 30}), SplitSettings(), seed=1)
    assert all(b[p] == a[p] for p in a)


def test_hold_out_study_is_never_trained_on():
    out = assign_splits(
        _people({"study_a": 20, "study_e": 10}), SplitSettings(hold_out_study="study_e"), 1
    )
    assert {out[p] for p in out if p.startswith("study_e")} == {"held_out_study"}
    with pytest.raises(ValueError):
        assign_splits(_people({"study_a": 5}), SplitSettings(hold_out_study="nope"), 1)


def test_overlap_is_detected():
    with pytest.raises(SplitLeakError):
        assert_disjoint({"train": ["s:1", "s:2"], "test": ["s:2"]})
