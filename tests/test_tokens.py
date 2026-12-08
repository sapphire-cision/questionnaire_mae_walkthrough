import math

import numpy as np

from qmae.batching import collate
from qmae.tokens import build_sequences, single_visit


def test_null_responses_produce_no_tokens(small_data):
    rows, registry = small_data["rows"], small_data["registry"]
    seqs = {s.participant: s for s in build_sequences(rows, registry)}
    observed_counts = {}
    for r in rows:
        if r["value"] is not None:
            observed_counts[r["participant"]] = observed_counts.get(r["participant"], 0) + 1
    assert any(r["value"] is None for r in rows)
    assert {p: len(s) for p, s in seqs.items()} == observed_counts


def test_token_values_are_scaled_by_each_items_own_range(small_data):
    seqs = build_sequences(small_data["rows"], small_data["registry"])
    for s in seqs[:20]:
        top = np.array([small_data["registry"].items[i].n_levels - 1 for i in s.item])
        assert np.allclose(s.value, s.level / top)
        assert (s.value >= 0).all() and (s.value <= 1).all()


def test_order_only_studies_have_nan_days_and_ordered_visits(small_data):
    seqs = build_sequences(small_data["rows"], small_data["registry"])
    c = [s for s in seqs if s.study == "study_c"]
    assert c and all(np.isnan(s.days).all() for s in c)
    for s in c:
        assert list(np.unique(s.visit)) == list(range(s.n_visits))


def test_padding_mask_and_time_known(small_data):
    seqs = build_sequences(small_data["rows"], small_data["registry"])
    timed = next(s for s in seqs if s.study == "study_a")
    untimed = next(s for s in seqs if s.study == "study_c")
    batch = collate([timed, untimed], max_visits=8)
    length = max(len(timed), len(untimed))
    assert batch.shape == (2, length)
    for i, s in enumerate((timed, untimed)):
        assert not batch.pad[i, : len(s)].any()
        assert batch.pad[i, len(s) :].all()
    assert batch.time_known[0, : len(timed)].all()
    assert not batch.time_known[1].any()
    assert not batch.time_known[batch.pad].any()


def test_single_visit_reindexes_to_visit_zero(small_data):
    seqs = build_sequences(small_data["rows"], small_data["registry"])
    s = next(s for s in seqs if s.n_visits >= 3)
    one = single_visit(s, 2)
    assert (one.visit == 0).all() and one.sessions == [s.sessions[2]]
    assert not math.isnan(float(one.days[0])) or s.study in ("study_c", "study_e")


def test_registry_is_stable_and_naturally_ordered(small_data):
    registry = small_data["registry"]
    names = [e.item for e in registry.items]
    assert names.index("mood_scale_a.q02") < names.index("mood_scale_a.q09")
    assert registry.index_of("wellbeing_scale_c.q08") == registry.size - 1
    assert registry.items[registry.index_of("energy_scale_d.q02")].reverse_keyed
