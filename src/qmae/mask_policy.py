"""Which tokens to hide during training.

Three policies are combined (a token is hidden if any policy hides it):

* random: each response is hidden independently with `random_rate`;
* instrument: with `instrument_prob`, one whole instrument at one visit is hidden, so the model must
  predict a questionnaire from other questionnaires instead of from its own sibling items;
* future: with `future_prob`, every visit from a random cut point onward is hidden, so the model
  is asked for a later visit given only earlier ones, queried at the later visit's time.

Guarantees, checked by tests: padding is never hidden, each participant always retains a visible
token, and any participant with more than one token gets a hidden token too.
"""

from __future__ import annotations

import torch

from qmae.batching import Batch
from qmae.settings import MaskSettings


def sample_hidden(batch: Batch, settings: MaskSettings, generator: torch.Generator) -> torch.Tensor:
    valid = ~batch.pad
    hidden = (torch.rand(batch.shape, generator=generator) < settings.random_rate) & valid
    b, _ = batch.shape
    for i in range(b):
        row_valid = valid[i]
        if torch.rand((), generator=generator) < settings.instrument_prob:
            groups = torch.unique(batch.visit[i][row_valid] * 1000 + batch.instrument[i][row_valid])
            pick = groups[torch.randint(len(groups), (), generator=generator)]
            hidden[i] |= row_valid & (batch.visit[i] * 1000 + batch.instrument[i] == pick)
        n_visits = int(batch.visit[i][row_valid].max()) + 1
        if n_visits >= 2 and torch.rand((), generator=generator) < settings.future_prob:
            cut = int(torch.randint(1, n_visits, (), generator=generator))
            hidden[i] |= row_valid & (batch.visit[i] >= cut)
    return enforce_guarantees(hidden, batch, generator)


def enforce_guarantees(
    hidden: torch.Tensor, batch: Batch, generator: torch.Generator
) -> torch.Tensor:
    hidden = hidden & ~batch.pad
    for i in range(batch.shape[0]):
        valid_idx = torch.nonzero(~batch.pad[i]).flatten()
        if hidden[i, valid_idx].all():
            # keep the earliest-visit token with the lowest position visible
            first = valid_idx[torch.argmin(batch.visit[i, valid_idx])]
            hidden[i, first] = False
        if len(valid_idx) >= 2 and not hidden[i, valid_idx].any():
            hidden[i, valid_idx[torch.randint(len(valid_idx), (), generator=generator)]] = True
    return hidden
