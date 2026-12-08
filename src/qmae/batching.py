"""Pad variable-length participant sequences into one batch.

Participants differ in how many visits they attended and how many items each visit had, so a batch
is padded to its longest sequence. `pad` is True at padding positions; every attention call and every
loss term must exclude them. Time that is null travels as `days = 0` with `time_known = False`, so the
model can tell "baseline" apart from "unknown".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from qmae.tokens import ParticipantSequence


@dataclass
class Batch:
    item: torch.Tensor  # long [B, L]
    level: torch.Tensor  # long [B, L]
    value: torch.Tensor  # float [B, L]
    days: torch.Tensor  # float [B, L], 0 where unknown or padded
    time_known: torch.Tensor  # bool [B, L]
    visit: torch.Tensor  # long [B, L]
    instrument: torch.Tensor  # long [B, L]
    pad: torch.Tensor  # bool [B, L], True = padding

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.item.shape)


def collate(sequences: list[ParticipantSequence], max_visits: int) -> Batch:
    if not sequences:
        raise ValueError("cannot collate an empty list of sequences")
    too_long = [s.participant for s in sequences if s.n_visits > max_visits]
    if too_long:
        raise ValueError(f"participants exceed max_visits={max_visits}: {too_long[:3]}")
    length = max(len(s) for s in sequences)
    b = len(sequences)

    def stack(name: str, dtype, fill) -> np.ndarray:
        out = np.full((b, length), fill, dtype=dtype)
        for i, s in enumerate(sequences):
            out[i, : len(s)] = getattr(s, name)
        return out

    pad = np.ones((b, length), dtype=bool)
    for i, s in enumerate(sequences):
        pad[i, : len(s)] = False
    days = stack("days", np.float32, np.nan)
    known = ~np.isnan(days) & ~pad
    return Batch(
        item=torch.from_numpy(stack("item", np.int64, 0)),
        level=torch.from_numpy(stack("level", np.int64, 0)),
        value=torch.from_numpy(stack("value", np.float32, 0.0)),
        days=torch.from_numpy(np.where(known, days, 0.0).astype(np.float32)),
        time_known=torch.from_numpy(known),
        visit=torch.from_numpy(stack("visit", np.int64, 0)),
        instrument=torch.from_numpy(stack("instrument", np.int64, 0)),
        pad=torch.from_numpy(pad),
    )


def iterate_batches(
    sequences: list[ParticipantSequence],
    batch_participants: int,
    max_visits: int,
    rng: np.random.Generator | None = None,
    bucket: int = 8,
):
    """Yield (indices, Batch).

    With an rng, participants are shuffled, then sorted by length inside windows of `bucket` batches
    so each batch pads less, then the batch order is shuffled again. Without an rng the order is fixed.
    """
    order = np.arange(len(sequences))
    if rng is not None:
        rng.shuffle(order)
        window = batch_participants * bucket
        lengths = np.array([len(s) for s in sequences])
        order = np.concatenate(
            [
                chunk[np.argsort(lengths[chunk], kind="stable")]
                for chunk in np.array_split(order, max(1, int(np.ceil(len(order) / window))))
            ]
        )
    batches = [
        order[start : start + batch_participants]
        for start in range(0, len(order), batch_participants)
    ]
    if rng is not None:
        batches = [batches[i] for i in rng.permutation(len(batches))]
    for idx in batches:
        yield idx, collate([sequences[i] for i in idx], max_visits)
