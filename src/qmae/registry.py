"""Item registry: the fixed list of items the model knows, with their scales.

The registry gives each item a stable integer index and records its range, so tokens, the loss, and
the baselines all agree on what level 0 of `energy_scale_d.q03` means. It is built from the
instrument catalog (not from whatever happens to appear in one data file), then annotated with how
often each item was observed and in which studies. An item index never depends on study order.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from qmae.catalog import INSTRUMENTS
from qmae.provenance import stamp
from qmae.schema import SchemaError
from qmae.timeline import label_sort_key


@dataclass(frozen=True)
class ItemEntry:
    item: str
    index: int
    instrument: str
    low: int
    high: int
    reverse_keyed: bool
    n_observed: int
    studies: tuple[str, ...]

    @property
    def n_levels(self) -> int:
        return self.high - self.low + 1


@dataclass(frozen=True)
class ItemRegistry:
    items: tuple[ItemEntry, ...]

    def __post_init__(self) -> None:
        if [e.index for e in self.items] != list(range(len(self.items))):
            raise SchemaError("[registry] item indices must be 0..n-1 in order")

    @property
    def size(self) -> int:
        return len(self.items)

    def index_of(self, item: str) -> int:
        for entry in self.items:
            if entry.item == item:
                return entry.index
        raise KeyError(f"item {item!r} is not in the registry")

    def instruments(self) -> list[str]:
        return sorted({e.instrument for e in self.items}, key=label_sort_key)

    def to_json(self) -> str:
        return json.dumps([asdict(e) for e in self.items], indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> ItemRegistry:
        entries = json.loads(text)
        return cls(tuple(ItemEntry(**{**e, "studies": tuple(e["studies"])}) for e in entries))


def build_registry(rows: list[dict]) -> ItemRegistry:
    observed: dict[str, int] = {}
    studies: dict[str, set[str]] = {}
    for r in rows:
        if r["value"] is not None:
            observed[r["item"]] = observed.get(r["item"], 0) + 1
            studies.setdefault(r["item"], set()).add(r["study"])
    names = [item for spec in INSTRUMENTS.values() for item in spec.item_ids()]
    unknown = {r["item"] for r in rows} - set(names)
    if unknown:
        raise SchemaError(f"[registry] items not in the catalog: {sorted(unknown)[:5]}")
    names.sort(key=label_sort_key)
    entries = []
    for index, item in enumerate(names):
        spec = INSTRUMENTS[item.split(".", 1)[0]]
        number = int(item.rsplit(".q", 1)[1])
        entries.append(
            ItemEntry(
                item=item,
                index=index,
                instrument=spec.name,
                low=spec.low,
                high=spec.high,
                reverse_keyed=number in spec.reverse_keyed,
                n_observed=observed.get(item, 0),
                studies=tuple(sorted(studies.get(item, set()), key=label_sort_key)),
            )
        )
    return ItemRegistry(tuple(entries))


def write_registry(registry: ItemRegistry, path: str | Path, source: str | Path) -> Path:
    path = Path(path)
    path.write_text(registry.to_json())
    stamp(path, "registry", [source], ["item order = natural sort of item ids from the catalog"])
    return path


def load_registry(path: str | Path) -> ItemRegistry:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"registry not found: {path}")
    return ItemRegistry.from_json(path.read_text())
