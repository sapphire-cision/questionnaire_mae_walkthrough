import pytest

from qmae.provenance import check_stamp, stamp


def test_stamp_records_inputs_and_detects_later_edits(tmp_path):
    src = tmp_path / "in.txt"
    src.write_text("a")
    out = tmp_path / "out.txt"
    out.write_text("b")
    stamp(out, "unit", [src], ["example assumption"])
    record = check_stamp(out)
    assert record["inputs"][0]["file"] == "in.txt"
    assert record["assumptions"] == ["example assumption"]
    assert "git_hash" in record["code"]
    out.write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        check_stamp(out)


def test_stamp_refuses_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        stamp(tmp_path / "nope", "unit", [], [])
