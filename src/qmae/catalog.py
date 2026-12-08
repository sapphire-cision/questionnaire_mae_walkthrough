"""Invented instruments used throughout the walkthrough.

None of these is a real questionnaire. They mimic the features that make real item-level data awkward:
scales with different numbers of response levels, scales that start at 1 instead of 0, and items
stored in the opposite direction from their neighbours (reverse-keyed), which must be flipped before
they can be compared.

Canonical direction everywhere downstream: a higher value means more of the symptom.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InstrumentSpec:
    name: str
    item_count: int
    low: int
    high: int
    reverse_keyed: tuple[int, ...] = ()  # 1-based item numbers stored in the opposite direction

    @property
    def n_levels(self) -> int:
        return self.high - self.low + 1

    def item_ids(self) -> list[str]:
        return [item_id(self.name, k) for k in range(1, self.item_count + 1)]


def item_id(instrument: str, number: int) -> str:
    return f"{instrument}.q{number:02d}"


INSTRUMENTS: dict[str, InstrumentSpec] = {
    spec.name: spec
    for spec in (
        InstrumentSpec("mood_scale_a", item_count=9, low=0, high=3),
        InstrumentSpec("anxiety_scale_b", item_count=7, low=0, high=3),
        InstrumentSpec(
            "wellbeing_scale_c", item_count=8, low=0, high=4, reverse_keyed=(2, 4, 5, 7)
        ),
        InstrumentSpec("energy_scale_d", item_count=6, low=1, high=5, reverse_keyed=(2, 5)),
        InstrumentSpec("stress_scale_e", item_count=5, low=0, high=10),
    )
}


def instrument_of(item: str) -> InstrumentSpec:
    name = item.split(".", 1)[0]
    if name not in INSTRUMENTS:
        raise KeyError(f"item {item!r} belongs to no known instrument")
    return INSTRUMENTS[name]
