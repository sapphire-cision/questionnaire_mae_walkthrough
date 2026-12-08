"""Session labels to a shared time axis.

Studies name their visits differently: `baseline, week_2, week_12`, `month_0, month_6`, `visit_1,
visit_2`. Two facts can be read from a label, and they are kept separate:

* order: where the visit falls within the study, which every scheme here provides;
* time: days from baseline, which only some schemes provide.

When a label gives order but no duration (`visit_3`, `wave_2`), the time is null. It is never guessed
from typical spacing. The model receives a learned "time unknown" signal for those tokens instead.

Two checks fail loudly: labels must sort in true numeric order (`week_2` before `week_10`), and a
study whose labels carry durations must not collapse onto a single time value.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

DAYS_PER_UNIT = {"day": 1, "week": 7, "month": 30}
ORDINAL_ONLY_UNITS = ("visit", "wave")
_LABEL = re.compile(r"^(?P<unit>[a-z]+)_(?P<n>\d+)$")
BASELINE_LABELS = ("baseline",)


class TimeAxisError(ValueError):
    """Raised when a study's session labels do not yield a consistent time axis."""


@dataclass(frozen=True)
class SessionTime:
    label: str
    order: int  # 0-based position among the study's labels, from true numeric sorting
    days: float | None  # days from baseline; None when the label gives order only


def label_sort_key(label: str) -> tuple:
    """Natural sort key: digit runs compare as integers, so `week_2` sorts before `week_10`."""
    parts = re.split(r"(\d+)", label)
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in parts if p != "")


def label_days(label: str) -> float | None:
    """Days from baseline implied by a label, or None if the label carries order only."""
    if label in BASELINE_LABELS:
        return 0.0
    match = _LABEL.match(label)
    if match is None:
        raise TimeAxisError(f"session label {label!r} matches no known labelling scheme")
    unit, n = match["unit"], int(match["n"])
    if unit in DAYS_PER_UNIT:
        return float(n * DAYS_PER_UNIT[unit])
    if unit in ORDINAL_ONLY_UNITS:
        return None
    raise TimeAxisError(f"session label {label!r} uses unknown unit {unit!r}")


def _scheme_rank(label: str) -> tuple:
    # A bare "baseline" label sorts before every numbered label of the same study.
    return (0,) if label in BASELINE_LABELS else (1, *label_sort_key(label))


def build_timeline(labels: Iterable[str]) -> dict[str, SessionTime]:
    """Order a study's distinct labels and attach days from baseline, checking consistency."""
    distinct = sorted(set(labels), key=_scheme_rank)
    if not distinct:
        raise TimeAxisError("a study has no session labels")
    days = [label_days(lab) for lab in distinct]
    known = [d for d in days if d is not None]
    if known and len(known) != len(days):
        raise TimeAxisError(
            f"labels mix durations and order-only schemes: {distinct}; refusing to guess the gaps"
        )
    timeline = {
        lab: SessionTime(lab, order, d)
        for order, (lab, d) in enumerate(zip(distinct, days, strict=True))
    }
    check_not_collapsed(timeline.values())
    return timeline


def check_not_collapsed(times: Iterable[SessionTime]) -> None:
    """Fail if a study's timed labels share a single value, or if their days run against label order."""
    timed = sorted((t for t in times if t.days is not None), key=lambda t: t.order)
    if len(timed) < 2:
        return
    values = [t.days for t in timed]
    if len(set(values)) == 1:
        raise TimeAxisError(
            f"time axis collapsed: labels {[t.label for t in timed]} all map to day {values[0]}"
        )
    if any(b <= a for a, b in zip(values, values[1:], strict=False)):
        raise TimeAxisError(
            f"label order and day order disagree: {[(t.label, t.days) for t in timed]}"
        )
