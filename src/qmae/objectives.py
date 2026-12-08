"""Reconstruction loss, computed on hidden positions only.

`ordinal` is the negative log-likelihood of the observed level under the cumulative-logit head, so
predicting 3 when the answer was 0 costs more than predicting 1, and each item is judged on its own
number of levels. `mse` is squared error on the [0, 1] scale, kept as a simpler comparison.

Visible positions contribute nothing: the model could copy them, so scoring them would reward
copying. Padding contributes nothing because it is not data.
"""

from __future__ import annotations

import torch

from qmae.batching import Batch
from qmae.mae import QuestionnaireMAE


def reconstruction_loss(
    model: QuestionnaireMAE, score: torch.Tensor, batch: Batch, hidden: torch.Tensor, kind: str
) -> torch.Tensor:
    target = hidden & ~batch.pad
    n = target.sum()
    if n == 0:
        raise ValueError("no hidden positions in this batch; the loss would be undefined")
    if kind == "ordinal":
        probs = model.level_probs(score, batch.item)
        picked = probs.gather(-1, batch.level.unsqueeze(-1)).squeeze(-1)
        per_token = -torch.log(picked.clamp(min=1e-6))
    elif kind == "mse":
        per_token = (torch.sigmoid(score) - batch.value) ** 2
    else:
        raise ValueError(f"unknown loss kind {kind!r}")
    return (per_token * target).sum() / n
