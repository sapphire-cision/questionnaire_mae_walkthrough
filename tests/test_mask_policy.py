import torch

from qmae.batching import collate
from qmae.mask_policy import sample_hidden
from qmae.settings import MaskSettings
from qmae.tokens import build_sequences


def _batch(small_data, n=24):
    seqs = build_sequences(small_data["rows"], small_data["registry"])
    return seqs[:n], collate(seqs[:n], max_visits=8)


def test_guarantees_hold_for_every_policy_mix(small_data):
    _, batch = _batch(small_data)
    gen = torch.Generator().manual_seed(0)
    for settings in (MaskSettings(0.95, 1.0, 1.0), MaskSettings(0.0, 0.0, 0.0), MaskSettings()):
        for _ in range(5):
            hidden = sample_hidden(batch, settings, gen)
            assert not (hidden & batch.pad).any()
            visible = ~hidden & ~batch.pad
            assert visible.any(dim=1).all()
            assert hidden.any(dim=1).all()


def test_instrument_policy_hides_a_whole_instrument_at_one_visit(small_data):
    _, batch = _batch(small_data)
    hidden = sample_hidden(batch, MaskSettings(0.0, 1.0, 0.0), torch.Generator().manual_seed(1))
    for i in range(batch.shape[0]):
        groups = {
            (int(v), int(k))
            for v, k, h in zip(batch.visit[i], batch.instrument[i], hidden[i], strict=True)
            if h
        }
        valid = ~batch.pad[i]
        group_sizes = {
            g: int(((batch.visit[i] == g[0]) & (batch.instrument[i] == g[1]) & valid).sum())
            for g in groups
        }
        if len(groups) == 1:  # unless the guarantee had to restore a visible token
            (g,) = groups
            assert int(hidden[i].sum()) in (group_sizes[g], group_sizes[g] - 1)


def test_future_policy_hides_every_visit_after_the_cut(small_data):
    seqs, batch = _batch(small_data)
    hidden = sample_hidden(batch, MaskSettings(0.0, 0.0, 1.0), torch.Generator().manual_seed(2))
    for i, s in enumerate(seqs):
        if s.n_visits < 2:
            continue
        valid = ~batch.pad[i]
        hidden_visits = set(batch.visit[i][hidden[i]].tolist())
        cut = min(hidden_visits)
        assert cut >= 1
        assert (hidden[i] == (valid & (batch.visit[i] >= cut))).all()
