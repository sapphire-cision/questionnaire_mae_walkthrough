import pytest

from qmae.timeline import (
    SessionTime,
    TimeAxisError,
    build_timeline,
    check_not_collapsed,
    label_sort_key,
)


def test_natural_order_puts_week_2_before_week_10():
    labels = ["week_10", "week_2", "week_1", "baseline", "week_12"]
    timeline = build_timeline(labels)
    ordered = sorted(timeline, key=lambda lab: timeline[lab].order)
    assert ordered == ["baseline", "week_1", "week_2", "week_10", "week_12"]
    assert sorted(["wave_10", "wave_2", "wave_1"], key=label_sort_key) == [
        "wave_1",
        "wave_2",
        "wave_10",
    ]


def test_days_from_baseline_for_labels_with_durations():
    timeline = build_timeline(["month_0", "month_3", "month_12"])
    assert [timeline[k].days for k in ("month_0", "month_3", "month_12")] == [0.0, 90.0, 360.0]
    assert build_timeline(["baseline", "week_2"])["week_2"].days == 14.0


def test_order_only_labels_get_null_time_but_keep_order():
    timeline = build_timeline(["visit_3", "visit_1", "visit_2"])
    assert all(t.days is None for t in timeline.values())
    assert [timeline[f"visit_{k}"].order for k in (1, 2, 3)] == [0, 1, 2]


def test_mixed_schemes_are_refused_rather_than_guessed():
    with pytest.raises(TimeAxisError, match="refusing to guess"):
        build_timeline(["baseline", "visit_2"])


def test_collapsed_time_axis_fails():
    collapsed = [SessionTime("a_1", 0, 0.0), SessionTime("a_2", 1, 0.0), SessionTime("a_3", 2, 0.0)]
    with pytest.raises(TimeAxisError, match="collapsed"):
        check_not_collapsed(collapsed)
    with pytest.raises(TimeAxisError, match="collapsed"):
        build_timeline(["day_0", "week_0", "month_0"])


def test_time_order_must_agree_with_label_order():
    with pytest.raises(TimeAxisError, match="disagree"):
        check_not_collapsed([SessionTime("x", 0, 30.0), SessionTime("y", 1, 10.0)])


def test_unknown_labels_fail_loudly():
    with pytest.raises(TimeAxisError):
        build_timeline(["followup"])
    with pytest.raises(TimeAxisError):
        build_timeline(["fortnight_2"])


def test_harmonized_synthetic_time_axis(small_data):
    times_by_study = {}
    for r in small_data["rows"]:
        times_by_study.setdefault(r["study"], set()).add(r["days_from_baseline"])
    # invented order-only studies carry null time everywhere
    assert times_by_study["study_c"] == {None}
    assert times_by_study["study_e"] == {None}
    # timed studies have a real spread of times, never one collapsed value
    for study in ("study_a", "study_b", "study_d"):
        assert None not in times_by_study[study]
        assert len(times_by_study[study]) >= 3
