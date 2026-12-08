import pytest
import torch

from qmae.batching import collate
from qmae.mae import QuestionnaireMAE
from qmae.mask_policy import sample_hidden
from qmae.objectives import reconstruction_loss
from qmae.settings import MaskSettings, ModelSettings
from qmae.tokens import build_sequences


@pytest.fixture
def setup(small_data):
    torch.manual_seed(0)
    registry = small_data["registry"]
    model = QuestionnaireMAE(
        [e.n_levels for e in registry.items],
        len(registry.instruments()),
        ModelSettings(width=16, n_heads=2, encoder_layers=1, dropout=0.0),
    ).eval()
    seqs = build_sequences(small_data["rows"], registry)[:10]
    batch = collate(seqs, max_visits=8)
    hidden = sample_hidden(batch, MaskSettings(), torch.Generator().manual_seed(4))
    with torch.no_grad():
        score, _ = model(batch, hidden)
    return model, batch, hidden, score


@pytest.mark.parametrize("kind", ["ordinal", "mse"])
def test_loss_ignores_visible_and_padded_positions(setup, kind):
    model, batch, hidden, score = setup
    base = reconstruction_loss(model, score, batch, hidden, kind)
    not_target = ~hidden | batch.pad
    batch.level = torch.where(not_target, torch.zeros_like(batch.level), batch.level)
    batch.value = torch.where(not_target, torch.zeros_like(batch.value), batch.value)
    noisy = torch.where(not_target, score + 5.0, score)
    assert torch.allclose(base, reconstruction_loss(model, noisy, batch, hidden, kind))
    shifted = torch.where(hidden & ~batch.pad, score + 1.0, score)
    assert not torch.allclose(base, reconstruction_loss(model, shifted, batch, hidden, kind))


def test_loss_needs_hidden_positions(setup):
    model, batch, _, score = setup
    with pytest.raises(ValueError, match="no hidden"):
        reconstruction_loss(model, score, batch, torch.zeros_like(batch.pad), "ordinal")


def test_ordinal_probabilities_respect_each_items_scale(setup):
    model, batch, _, score = setup
    probs = model.level_probs(score, batch.item)
    assert torch.allclose(probs.sum(-1), torch.ones_like(score), atol=1e-5)
    n_levels = model.n_levels[batch.item]
    beyond = torch.arange(model.max_levels) >= n_levels.unsqueeze(-1)
    assert (probs[beyond] == 0).all()
    ev = model.expected_value(score, batch.item, "ordinal")
    assert ((ev >= 0) & (ev <= 1)).all()


def test_cutpoints_are_ordered(setup):
    model, batch, _, _ = setup
    cuts = model.cutpoints(batch.item)
    assert (torch.diff(cuts, dim=-1) > 0).all()
