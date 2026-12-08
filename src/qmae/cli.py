"""Command line: make-data, harmonize, train, evaluate, and demo (all stages at small scale)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from qmae.harmonize import harmonize, load_canonical
from qmae.registry import build_registry, write_registry
from qmae.settings import read_config
from qmae.synth import generate
from qmae.trainer import run_training

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def cmd_make_data(args) -> None:
    written = generate(args.out, seed=args.seed, size_scale=args.size_scale)
    print(f"wrote {len(written) - 1} synthetic studies and ground truth under {args.out}")


def cmd_harmonize(args) -> None:
    out = harmonize(args.raw, args.out)
    registry = build_registry(load_canonical(out["table"]))
    write_registry(registry, Path(args.out) / "registry.json", out["table"])
    print(f"wrote {out['table']}, {out['audit']}, and the item registry")


def _config(args):
    path = args.config if args.config else (DEFAULT_CONFIG if DEFAULT_CONFIG.is_file() else None)
    return read_config(path, args.set)


def cmd_train(args) -> None:
    config = _config(args)
    run_folder = run_training(args.data, args.runs, config, args.set)
    print(f"run saved to {run_folder}")


def cmd_evaluate(args) -> None:
    from qmae.evaluation import run_evaluation

    report = run_evaluation(args.run, args.data, args.truth)
    print((Path(args.run) / "evaluation.md").read_text())
    return report


def cmd_demo(args) -> None:
    from qmae.evaluation import run_evaluation

    work = Path(args.workdir)
    if work.exists() and any(work.iterdir()):
        raise SystemExit(f"demo folder {work} is not empty; remove it or pass --workdir")
    t0 = time.perf_counter()
    raw, data, runs = work / "raw", work / "harmonized", work / "runs"
    generate(raw, seed=args.seed, size_scale=args.size_scale)
    out = harmonize(raw, data)
    write_registry(
        build_registry(load_canonical(out["table"])), data / "registry.json", out["table"]
    )
    print(f"[demo] data generated and harmonized in {time.perf_counter() - t0:.1f}s")
    base = list(args.set)
    for name, extra in (("main", []), ("leave_out_study_e", ["split.hold_out_study=study_e"])):
        overrides = [*base, f"run_label={name}", *extra]
        config = read_config(args.config or DEFAULT_CONFIG, overrides)
        t1 = time.perf_counter()
        run_folder = run_training(data, runs, config, overrides, log=lambda m: None)
        print(f"[demo] trained {name} in {time.perf_counter() - t1:.1f}s")
        run_evaluation(run_folder, data, raw / "_truth" / "latents.csv")
        print((run_folder / "evaluation.md").read_text())
    print(f"[demo] finished in {time.perf_counter() - t0:.1f}s; outputs under {work}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qmae", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("make-data", help="write synthetic raw study tables")
    p.add_argument("--out", default="data/raw")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size-scale", type=float, default=1.0)
    p.set_defaults(func=cmd_make_data)

    p = sub.add_parser("harmonize", help="raw tables to the long canonical table and registry")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--out", default="data/harmonized")
    p.set_defaults(func=cmd_harmonize)

    for name, func in (("train", cmd_train), ("demo", cmd_demo)):
        p = sub.add_parser(name, help="train one run" if name == "train" else "run every stage")
        p.add_argument("--config", default=None)
        p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
        if name == "train":
            p.add_argument("--data", default="data/harmonized")
            p.add_argument("--runs", default="runs")
        else:
            p.add_argument("--workdir", default="demo_out")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--size-scale", type=float, default=1.0)
        p.set_defaults(func=func)

    p = sub.add_parser("evaluate", help="score a trained run against simple methods")
    p.add_argument("--run", required=True)
    p.add_argument("--data", default="data/harmonized")
    p.add_argument("--truth", default="data/raw/_truth/latents.csv")
    p.set_defaults(func=cmd_evaluate)
    return parser


def entry(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(entry())
