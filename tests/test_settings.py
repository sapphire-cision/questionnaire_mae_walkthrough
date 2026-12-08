import pytest

from qmae.settings import read_config


def test_unknown_config_keys_are_rejected():
    with pytest.raises(ValueError, match="unknown config keys"):
        read_config(None, ["model.use_tiem_encoding=false"])


def test_overrides_are_typed_and_validated():
    config = read_config(None, ["model.use_time_encoding=false", "train.lr=0.01"])
    assert config.model.use_time_encoding is False and config.train.lr == 0.01
    with pytest.raises(ValueError, match="value_encoding"):
        read_config(None, ["model.value_encoding=onehot"])
    with pytest.raises(ValueError, match="sum to 1"):
        read_config(None, ["split.test=0.5"])
