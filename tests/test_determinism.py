import torch

from qmae.settings import read_config
from qmae.trainer import prepare, train_model


def _train(small_data, config):
    prepared = prepare(small_data["data"], config)
    model, history, _ = train_model(prepared, config, log=lambda m: None)
    return model.state_dict(), history


def test_same_seed_gives_identical_weights_and_history(small_data, tiny_config):
    a, hist_a = _train(small_data, tiny_config)
    b, hist_b = _train(small_data, tiny_config)
    assert [h["val_loss"] for h in hist_a] == [h["val_loss"] for h in hist_b]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_different_seed_gives_different_weights(small_data, tiny_config):
    a, _ = _train(small_data, tiny_config)
    other = read_config(
        None,
        [
            "seed=99",
            "model.width=16",
            "model.n_heads=2",
            "model.encoder_layers=1",
            "model.dropout=0.0",
            "train.epochs=2",
            "train.batch_participants=16",
        ],
    )
    b, _ = _train(small_data, other)
    assert not all(torch.equal(a[k], b[k]) for k in a)
