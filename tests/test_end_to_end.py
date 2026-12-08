import json

from qmae.cli import entry
from qmae.provenance import check_stamp


def test_cli_runs_every_stage(tmp_path):
    raw, data, runs = tmp_path / "raw", tmp_path / "harmonized", tmp_path / "runs"
    assert entry(["make-data", "--out", str(raw), "--seed", "5", "--size-scale", "0.2"]) == 0
    assert entry(["harmonize", "--raw", str(raw), "--out", str(data)]) == 0
    tiny = [
        "--set",
        "model.width=16",
        "--set",
        "model.n_heads=2",
        "--set",
        "model.encoder_layers=1",
        "--set",
        "train.epochs=2",
        "--set",
        "eval.bootstrap=20",
        "--set",
        "run_label=smoke",
    ]
    assert entry(["train", "--data", str(data), "--runs", str(runs), *tiny]) == 0
    run = runs / "smoke"
    record = json.loads((run / "run_record.json").read_text())
    assert "git_hash" in record["code"] and record["selected_epoch"] in (1, 2)
    assert record["synthetic_data_only"] is True
    assert (
        entry(
            [
                "evaluate",
                "--run",
                str(run),
                "--data",
                str(data),
                "--truth",
                str(raw / "_truth" / "latents.csv"),
            ]
        )
        == 0
    )
    report = json.loads((run / "evaluation.json").read_text())
    tasks = [r["task"] for r in report["results"]]
    assert any("random cells" in t for t in tasks)
    assert any("whole instrument" in t for t in tasks)
    assert any("forecast" in t for t in tasks)
    assert any("corruption probe" in t for t in tasks)
    assert any("latent" in t for t in tasks)
    assert check_stamp(run / "evaluation.json")["stage"] == "evaluate"
    assert check_stamp(data / "registry.json")["stage"] == "registry"
