import json

import pytest
import yaml

from qmae.harmonize import harmonize, harmonize_study, validate_canonical
from qmae.provenance import check_stamp
from qmae.schema import SchemaError, write_csv


def _study(tmp_path, rows, missing_codes=(-9,), name="study_x"):
    d = tmp_path / name
    d.mkdir(parents=True)
    columns = ["pid", "visit", "wc1", "wc2", "ma1"]
    write_csv(d / "responses.csv", rows, columns)
    book = {
        "study": name,
        "id_column": "pid",
        "session_column": "visit",
        "missing_codes": list(missing_codes),
        "columns": {
            "wc1": "wellbeing_scale_c.q01",
            "wc2": "wellbeing_scale_c.q02",
            "ma1": "mood_scale_a.q01",
        },
    }
    (d / "codebook.yaml").write_text(yaml.safe_dump(book))
    return d


def _value(rows, participant, session, item):
    (match,) = [
        r
        for r in rows
        if (r["participant"], r["session"], r["item"]) == (participant, session, item)
    ]
    return match["value"]


def test_reverse_scoring_flips_only_reverse_keyed_items(tmp_path):
    # wellbeing_scale_c is 0..4 and item 2 is reverse-keyed; item 1 is not
    d = _study(
        tmp_path,
        [
            {"pid": "1", "visit": "week_0", "wc1": 1, "wc2": 1, "ma1": 2},
            {"pid": "1", "visit": "week_4", "wc1": 4, "wc2": 0, "ma1": 0},
        ],
    )
    rows, _ = harmonize_study(d)
    assert _value(rows, "study_x:1", "week_0", "wellbeing_scale_c.q01") == 1
    assert _value(rows, "study_x:1", "week_0", "wellbeing_scale_c.q02") == 3
    assert _value(rows, "study_x:1", "week_4", "wellbeing_scale_c.q02") == 4


def test_missing_codes_and_blanks_stay_null_and_are_never_imputed(tmp_path):
    d = _study(
        tmp_path,
        [
            {"pid": "1", "visit": "week_0", "wc1": -9, "wc2": "", "ma1": 2},
            {"pid": "2", "visit": "week_0", "wc1": 3, "wc2": 2, "ma1": 1},
        ],
    )
    rows, audit = harmonize_study(d)
    assert _value(rows, "study_x:1", "week_0", "wellbeing_scale_c.q01") is None
    assert _value(rows, "study_x:1", "week_0", "wellbeing_scale_c.q02") is None
    assert audit["missing_code_cells"] == 1
    assert audit["cells_null"] == 2


def test_unadministered_instrument_is_absent_not_null(tmp_path):
    d = _study(
        tmp_path,
        [
            {"pid": "1", "visit": "week_0", "wc1": "", "wc2": "", "ma1": 2},
            {"pid": "1", "visit": "week_2", "wc1": 1, "wc2": 1, "ma1": 2},
        ],
    )
    rows, _ = harmonize_study(d)
    week0 = [r["item"] for r in rows if r["session"] == "week_0"]
    assert week0 == ["mood_scale_a.q01"]


def test_out_of_range_values_become_null_and_are_audited(tmp_path):
    d = _study(
        tmp_path,
        [
            {"pid": "1", "visit": "week_0", "wc1": 7, "wc2": 2.5, "ma1": 3},
            {"pid": "2", "visit": "week_0", "wc1": 0, "wc2": 1, "ma1": 0},
        ],
    )
    rows, audit = harmonize_study(d)
    assert _value(rows, "study_x:1", "week_0", "wellbeing_scale_c.q01") is None
    assert _value(rows, "study_x:1", "week_0", "wellbeing_scale_c.q02") is None
    assert audit["out_of_range_cells"] == 2
    assert {e["raw_value"] for e in audit["out_of_range_examples"]} == {"7", "2.5"}


def test_bare_ids_from_different_studies_stay_different_people(tmp_path):
    raw = tmp_path / "raw"
    _study(
        raw,
        [
            {"pid": "0001", "visit": "week_0", "wc1": 1, "wc2": 1, "ma1": 1},
            {"pid": "0001", "visit": "week_2", "wc1": 1, "wc2": 1, "ma1": 1},
        ],
        name="study_x",
    )
    _study(
        raw,
        [
            {"pid": "0001", "visit": "week_0", "wc1": 2, "wc2": 2, "ma1": 2},
            {"pid": "0001", "visit": "week_2", "wc1": 1, "wc2": 1, "ma1": 1},
        ],
        name="study_y",
    )
    out = harmonize(raw, tmp_path / "out")
    text = out["table"].read_text()
    assert "study_x:0001" in text and "study_y:0001" in text
    assert check_stamp(out["table"])["stage"] == "harmonize"
    assert set(json.loads(out["audit"].read_text())) == {"study_x", "study_y"}


def test_schema_failures_are_loud(tmp_path):
    d = _study(tmp_path, [{"pid": "1", "visit": "week_0", "wc1": 1, "wc2": 1, "ma1": 1}])
    book = yaml.safe_load((d / "codebook.yaml").read_text())
    book["columns"]["zz9"] = "mood_scale_a.q01"
    (d / "codebook.yaml").write_text(yaml.safe_dump(book))
    with pytest.raises(SchemaError, match="missing columns"):
        harmonize_study(d)
    book["columns"] = {"wc1": "mood_scale_a.q42"}
    (d / "codebook.yaml").write_text(yaml.safe_dump(book))
    with pytest.raises(SchemaError, match="nonexistent item"):
        harmonize_study(d)


def test_duplicate_visits_fail(tmp_path):
    d = _study(
        tmp_path,
        [
            {"pid": "1", "visit": "week_0", "wc1": 1, "wc2": 1, "ma1": 1},
            {"pid": "1", "visit": "week_0", "wc1": 2, "wc2": 1, "ma1": 1},
        ],
    )
    with pytest.raises(SchemaError, match="duplicate"):
        harmonize_study(d)


def test_validate_canonical_rejects_out_of_range():
    row = {
        "participant": "s:1",
        "study": "s",
        "session": "week_0",
        "visit_order": 0,
        "days_from_baseline": 0.0,
        "item": "mood_scale_a.q01",
        "value": 9,
    }
    with pytest.raises(SchemaError, match="outside"):
        validate_canonical([row])


def test_synthetic_harmonization_audit(small_data):
    audit = json.loads((small_data["data"] / "audit.json").read_text())
    assert audit["study_c"]["time_scheme"] == "order_only"
    assert audit["study_a"]["time_scheme"] == "days"
    assert audit["study_b"]["missing_code_cells"] > 0
    assert all(r["value"] is None or r["value"] >= 0 for r in small_data["rows"])
