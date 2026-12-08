"""Canonical rows to per-participant token sequences.

One token per observed response: (item index, response level, value scaled to [0, 1], days from
baseline or null, visit index within the participant, instrument index). A null response produces no
token at all, so the model never sees a placeholder that could be mistaken for an answer of zero.

A participant's sequence holds every attended visit in study order, which is what lets masking hide
future visits and lets the forecast task ask about a later visit at its own time.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from qmae.registry import ItemRegistry
from qmae.schema import SchemaError
from qmae.timeline import label_sort_key


@dataclass
class ParticipantSequence:
    participant: str
    study: str
    item: np.ndarray  # int64 [n]
    level: np.ndarray  # int64 [n], 0-based response level
    value: np.ndarray  # float32 [n], level / (n_levels - 1)
    days: np.ndarray  # float32 [n], NaN where time is null
    visit: np.ndarray  # int64 [n], 0 = first attended visit
    instrument: np.ndarray  # int64 [n]
    sessions: list[str] = field(default_factory=list)  # label per visit index

    def __len__(self) -> int:
        return int(self.item.shape[0])

    @property
    def n_visits(self) -> int:
        return len(self.sessions)

    def validate(self, registry: ItemRegistry) -> None:
        n = len(self)
        for name in ("level", "value", "days", "visit", "instrument"):
            if getattr(self, name).shape != (n,):
                raise SchemaError(f"[tokens] {self.participant}: {name} has wrong shape")
        if n == 0:
            raise SchemaError(f"[tokens] {self.participant} has no observed responses")
        n_levels = np.array([registry.items[i].n_levels for i in self.item])
        if (self.level < 0).any() or (self.level >= n_levels).any():
            raise SchemaError(f"[tokens] {self.participant}: response level outside its scale")
        pairs = set(zip(self.visit.tolist(), self.item.tolist(), strict=True))
        if len(pairs) != n:
            raise SchemaError(f"[tokens] {self.participant}: an item appears twice in one visit")

    def subset(self, keep: np.ndarray) -> ParticipantSequence:
        """Tokens where `keep` is True; visit labels are kept as they are."""
        return ParticipantSequence(
            self.participant,
            self.study,
            self.item[keep],
            self.level[keep],
            self.value[keep],
            self.days[keep],
            self.visit[keep],
            self.instrument[keep],
            list(self.sessions),
        )


def build_sequences(rows: list[dict], registry: ItemRegistry) -> list[ParticipantSequence]:
    instruments = registry.instruments()
    cells_by_participant: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["value"] is not None:
            cells_by_participant[r["participant"]].append(r)
    sequences = []
    for participant in sorted(cells_by_participant, key=label_sort_key):
        cells = sorted(
            cells_by_participant[participant],
            key=lambda r: (r["visit_order"], label_sort_key(r["item"])),
        )
        orders = sorted({r["visit_order"] for r in cells})
        visit_of = {o: k for k, o in enumerate(orders)}
        sessions = [next(r["session"] for r in cells if r["visit_order"] == o) for o in orders]
        studies = {r["study"] for r in cells}
        if len(studies) != 1:
            raise SchemaError(f"[tokens] participant {participant} spans studies {studies}")
        entries = [registry.items[registry.index_of(r["item"])] for r in cells]
        seq = ParticipantSequence(
            participant=participant,
            study=studies.pop(),
            item=np.array([e.index for e in entries], dtype=np.int64),
            level=np.array(
                [r["value"] - e.low for r, e in zip(cells, entries, strict=True)], dtype=np.int64
            ),
            value=np.array(
                [
                    (r["value"] - e.low) / (e.high - e.low)
                    for r, e in zip(cells, entries, strict=True)
                ],
                dtype=np.float32,
            ),
            days=np.array(
                [
                    math.nan if r["days_from_baseline"] is None else r["days_from_baseline"]
                    for r in cells
                ],
                dtype=np.float32,
            ),
            visit=np.array([visit_of[r["visit_order"]] for r in cells], dtype=np.int64),
            instrument=np.array([instruments.index(e.instrument) for e in entries], dtype=np.int64),
            sessions=sessions,
        )
        seq.validate(registry)
        sequences.append(seq)
    return sequences


def single_visit(seq: ParticipantSequence, visit: int) -> ParticipantSequence:
    """One visit of a participant as its own sequence, re-indexed as visit 0."""
    keep = seq.visit == visit
    if not keep.any():
        raise ValueError(f"{seq.participant} has no tokens at visit {visit}")
    out = seq.subset(keep)
    out.visit = np.zeros_like(out.visit)
    out.sessions = [seq.sessions[visit]]
    return out
