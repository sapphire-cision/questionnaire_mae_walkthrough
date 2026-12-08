"""Evaluation: the model against simple methods, on participants it never trained on.

Tasks (all scored on the [0, 1] scale, intervals from a participant-level bootstrap):

1. random cells: hide a fixed random share of each held-out visit's responses and fill them in;
2. whole instrument: hide one entire instrument per visit (visits that include at least two instruments);
3. forecast: from a participant's earlier visits, predict every response at their last visit;
4. corruption probe: hide one instrument, embed the visit from what is left, and read the hidden items
   off the embedding with a ridge fit on training participants. A probe on an embedding that saw the
   hidden items is also reported, labelled invalid, to show how much that shortcut inflates scores;
5. latent recovery: linear probe from each visit representation to the generator's true latent
   factors, against probes on raw items and low-rank factors;
6. leave-one-study-out: tasks 1 and 2 on a study the model never saw (separate run).

For tasks 1 and 2 the model receives one visit at a time, the same information the simple methods
get; a second row shows the model when it may also read the participant's other visits.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from qmae.batching import collate
from qmae.mae import QuestionnaireMAE
from qmae.metrics import bootstrap_statistic, compare_imputers, weighted_r2
from qmae.partition import keyed_rng
from qmae.provenance import stamp
from qmae.registry import ItemRegistry
from qmae.run_record import read_record
from qmae.schema import read_csv
from qmae.settings import RunConfig, config_from_dict
from qmae.simple_methods import (
    ItemMean,
    LowRankCompletion,
    PersonMean,
    RidgeFromObserved,
    RidgeProbe,
    mean_filled_features,
)
from qmae.synth import FACTORS
from qmae.tokens import ParticipantSequence
from qmae.trainer import build_model, prepare

MODEL = "masked autoencoder"
MODEL_WITH_HISTORY = "masked autoencoder + other visits"


# --------------------------------------------------------------------------- visit table
@dataclass
class VisitTable:
    x: np.ndarray  # [n, items] values on [0, 1], NaN if not observed
    seq: np.ndarray  # index into the sequence list
    visit: np.ndarray  # visit index within the participant
    days: np.ndarray  # NaN when time is null
    pid: np.ndarray  # contiguous participant index for the bootstrap


def visit_table(sequences: list[ParticipantSequence], item_count: int) -> VisitTable:
    xs, seq_idx, visits, days = [], [], [], []
    for s_i, s in enumerate(sequences):
        for v in range(s.n_visits):
            keep = s.visit == v
            if not keep.any():
                continue
            row = np.full(item_count, np.nan)
            row[s.item[keep]] = s.value[keep]
            xs.append(row)
            seq_idx.append(s_i)
            visits.append(v)
            days.append(float(s.days[keep][0]))
    seq = np.array(seq_idx)
    return VisitTable(
        np.array(xs), seq, np.array(visits), np.array(days), np.unique(seq, return_inverse=True)[1]
    )


def _row_rng(seed: int, seq: ParticipantSequence, visit: int) -> np.random.Generator:
    return keyed_rng(seed, "eval", seq.participant, visit)


def random_cell_mask(table: VisitTable, seqs, rate: float, seed: int) -> np.ndarray:
    hide = np.zeros_like(table.x, dtype=bool)
    for r in range(len(table.x)):
        obs = np.flatnonzero(~np.isnan(table.x[r]))
        if len(obs) < 2:
            continue
        rng = _row_rng(seed, seqs[table.seq[r]], int(table.visit[r]))
        k = min(max(1, int(round(rate * len(obs)))), len(obs) - 1)
        hide[r, rng.choice(obs, size=k, replace=False)] = True
    return hide


def instrument_mask(table: VisitTable, seqs, registry: ItemRegistry, seed: int) -> np.ndarray:
    inst_of = np.array([registry.instruments().index(e.instrument) for e in registry.items])
    hide = np.zeros_like(table.x, dtype=bool)
    for r in range(len(table.x)):
        present = np.unique(inst_of[~np.isnan(table.x[r])])
        if len(present) < 2:
            continue
        pick = _row_rng(seed + 1, seqs[table.seq[r]], int(table.visit[r])).choice(present)
        hide[r] = (inst_of == pick) & ~np.isnan(table.x[r])
    return hide


# --------------------------------------------------------------------------- model calls
def _request(
    seq, registry, cells_visible, cells_query, days, visit
) -> tuple[ParticipantSequence, np.ndarray]:
    """Build a sequence from (item, value) visible cells and item-only query cells at one visit."""
    instruments = registry.instruments()
    items = np.array([i for i, _ in cells_visible] + list(cells_query), dtype=np.int64)
    values = np.array([v for _, v in cells_visible] + [0.0] * len(cells_query), dtype=np.float32)
    n = len(items)
    out = ParticipantSequence(
        seq.participant,
        seq.study,
        items,
        np.zeros(n, dtype=np.int64),
        values,
        np.full(n, days, dtype=np.float32),
        np.full(n, visit, dtype=np.int64),
        np.array([instruments.index(registry.items[i].instrument) for i in items], dtype=np.int64),
        ["eval"] * (visit + 1),
    )
    hidden = np.zeros(n, dtype=bool)
    hidden[len(cells_visible) :] = True
    return out, hidden


def _merge(parts: list[tuple[ParticipantSequence, np.ndarray]]):
    seqs, hiddens = zip(*parts, strict=True)
    s0 = seqs[0]
    merged = ParticipantSequence(
        s0.participant,
        s0.study,
        *(
            np.concatenate([getattr(s, f) for s in seqs])
            for f in ("item", "level", "value", "days", "visit", "instrument")
        ),
        ["eval"] * (max(int(s.visit.max()) for s in seqs) + 1),
    )
    return merged, np.concatenate(hiddens)


@torch.no_grad()
def predict_hidden(
    model: QuestionnaireMAE, kind: str, requests, batch_participants: int = 64
) -> list[np.ndarray]:
    out = []
    for start in range(0, len(requests), batch_participants):
        chunk = requests[start : start + batch_participants]
        batch = collate([s for s, _ in chunk], model.settings.max_visits)
        hidden = torch.zeros(batch.shape, dtype=torch.bool)
        for i, (_, h) in enumerate(chunk):
            hidden[i, : len(h)] = torch.from_numpy(h)
        score, _ = model(batch, hidden)
        pred = model.expected_value(score, batch.item, kind)
        for i, (_, h) in enumerate(chunk):
            out.append(pred[i, : len(h)][torch.from_numpy(h)].numpy())
    return out


@torch.no_grad()
def embed_visits(model, requests, batch_participants: int = 64) -> np.ndarray:
    """Pooled embedding of visit 0 of each request, computed from the tokens it shows."""
    out = []
    for start in range(0, len(requests), batch_participants):
        chunk = requests[start : start + batch_participants]
        batch = collate([s for s, _ in chunk], model.settings.max_visits)
        hidden = torch.zeros(batch.shape, dtype=torch.bool)
        for i, (_, h) in enumerate(chunk):
            hidden[i, : len(h)] = torch.from_numpy(h)
        out.append(model.visit_embeddings(batch, hidden)[:, 0].numpy())
    return np.concatenate(out)


def _cells(row: np.ndarray, mask: np.ndarray) -> list[tuple[int, float]]:
    return [(int(j), float(row[j])) for j in np.flatnonzero(mask)]


def model_impute(model, kind, table, seqs, registry, hide, with_history: bool) -> np.ndarray:
    preds = np.full(table.x.shape, np.nan)
    requests, rows = [], []
    for r in np.flatnonzero(hide.any(axis=1)):
        seq, v = seqs[table.seq[r]], int(table.visit[r])
        visible = ~np.isnan(table.x[r]) & ~hide[r]
        target = np.flatnonzero(hide[r])
        if not with_history:
            requests.append(
                _request(seq, registry, _cells(table.x[r], visible), target, table.days[r], 0)
            )
        else:
            parts = []
            for r2 in np.flatnonzero(table.seq == table.seq[r]):
                if r2 == r:
                    parts.append(
                        _request(
                            seq, registry, _cells(table.x[r], visible), target, table.days[r], v
                        )
                    )
                else:
                    parts.append(
                        _request(
                            seq,
                            registry,
                            _cells(table.x[r2], ~np.isnan(table.x[r2])),
                            [],
                            table.days[r2],
                            int(table.visit[r2]),
                        )
                    )
            requests.append(_merge(parts))
        rows.append((r, target))
    for (r, target), p in zip(rows, predict_hidden(model, kind, requests), strict=True):
        preds[r, target] = p
    return preds


# --------------------------------------------------------------------------- tasks
def _flatten(
    preds: dict[str, np.ndarray], truth: np.ndarray, hide: np.ndarray, pid_rows: np.ndarray
):
    r, c = np.nonzero(hide)
    pid = np.unique(pid_rows[r], return_inverse=True)[1]
    return {k: v[r, c] for k, v in preds.items()}, truth[r, c], c, pid


def imputation_task(name, model, kind, train_x, table, seqs, registry, hide, ev, history=True):
    if not hide.any():
        raise ValueError(f"task {name!r} hid no cells")
    x_in = np.where(hide, np.nan, table.x)
    methods = [
        ItemMean(),
        PersonMean(),
        RidgeFromObserved(ev.ridge_alpha),
        LowRankCompletion(ev.low_rank),
    ]
    preds = {MODEL: model_impute(model, kind, table, seqs, registry, hide, with_history=False)}
    if history:
        preds[MODEL_WITH_HISTORY] = model_impute(
            model, kind, table, seqs, registry, hide, with_history=True
        )
    for m in methods:
        preds[m.name] = m.train_on(train_x).impute(x_in)
    flat, truth, item, pid = _flatten(preds, table.x, hide, table.pid)
    return {
        "task": name,
        "rows": compare_imputers(flat, truth, item, pid, MODEL, ev.bootstrap, ev.eval_seed),
    }


def forecast_task(model, kind, train_x, seqs, registry, ev) -> list[dict]:
    """Predict the last visit from earlier ones, separately for timed and order-only studies."""
    item_mean = ItemMean().train_on(train_x).mean_
    results = []
    for group, timed in (("timed studies", True), ("order-only studies (time null)", False)):
        requests, truth, items, pids, locf, means = [], [], [], [], [], []
        for s_i, seq in enumerate(seqs):
            if seq.n_visits < 2 or (not np.isnan(seq.days).any()) != timed:
                continue
            last = seq.n_visits - 1
            parts = []
            history = np.full(len(item_mean), np.nan)
            for v in range(last):
                keep = seq.visit == v
                parts.append(
                    _request(
                        seq,
                        registry,
                        list(zip(seq.item[keep].tolist(), seq.value[keep].tolist(), strict=True)),
                        [],
                        float(seq.days[keep][0]),
                        v,
                    )
                )
                history[seq.item[keep]] = seq.value[keep]
            target = seq.visit == last
            parts.append(
                _request(
                    seq, registry, [], seq.item[target].tolist(), float(seq.days[target][0]), last
                )
            )
            requests.append(_merge(parts))
            truth.append(seq.value[target])
            items.append(seq.item[target])
            pids.append(np.full(target.sum(), s_i))
            locf.append(
                np.where(
                    np.isnan(history[seq.item[target]]),
                    item_mean[seq.item[target]],
                    history[seq.item[target]],
                )
            )
            means.append(item_mean[seq.item[target]])
        if not requests:
            continue
        preds = {
            MODEL: np.concatenate(predict_hidden(model, kind, requests)),
            "last observation carried forward": np.concatenate(locf),
            "item mean": np.concatenate(means),
        }
        pid = np.unique(np.concatenate(pids), return_inverse=True)[1]
        results.append(
            {
                "task": f"forecast last visit, {group}",
                "rows": compare_imputers(
                    preds,
                    np.concatenate(truth),
                    np.concatenate(items),
                    pid,
                    MODEL,
                    ev.bootstrap,
                    ev.eval_seed,
                ),
            }
        )
    return results


def _visit_requests(table, seqs, registry, show):
    return [
        _request(seqs[table.seq[r]], registry, _cells(table.x[r], show[r]), [], table.days[r], 0)
        for r in range(len(table.x))
    ]


def corruption_probe(model, train_tab, train_seqs, test_tab, test_seqs, registry, ev) -> dict:
    means = ItemMean().train_on(train_tab.x).mean_
    feats, hides = {}, {}
    for split, tab, seqs in (("train", train_tab, train_seqs), ("test", test_tab, test_seqs)):
        hide = instrument_mask(tab, seqs, registry, ev.eval_seed + 7)
        rows = hide.any(axis=1)
        sub = VisitTable(tab.x[rows], tab.seq[rows], tab.visit[rows], tab.days[rows], tab.pid[rows])
        h = hide[rows]
        visible = ~np.isnan(sub.x) & ~h
        feats[split] = {
            "embedding of corrupted visit (honest)": embed_visits(
                model, _visit_requests(sub, seqs, registry, visible)
            ),
            "raw items of corrupted visit": mean_filled_features(np.where(h, np.nan, sub.x), means),
            "embedding of full visit (invalid: saw targets)": embed_visits(
                model, _visit_requests(sub, seqs, registry, ~np.isnan(sub.x))
            ),
        }
        hides[split] = (sub, h)
    (tr, h_tr), (te, h_te) = hides["train"], hides["test"]
    preds = {k: np.full(te.x.shape, np.nan) for k in feats["test"]}
    for j in range(te.x.shape[1]):
        train_rows, test_rows = h_tr[:, j], h_te[:, j]
        if train_rows.sum() < 20 or not test_rows.any():
            continue
        for k in preds:
            probe = RidgeProbe(ev.ridge_alpha).train_on(
                feats["train"][k][train_rows], tr.x[train_rows, j]
            )
            preds[k][test_rows, j] = probe.impute(feats["test"][k][test_rows])
    scored = h_te & ~np.isnan(preds["raw items of corrupted visit"])
    flat, truth, item, pid = _flatten(preds, te.x, scored, te.pid)
    rows = compare_imputers(
        flat, truth, item, pid, "embedding of corrupted visit (honest)", ev.bootstrap, ev.eval_seed
    )
    return {"task": "corruption probe (one instrument hidden)", "rows": rows}


def load_truth(path: Path) -> dict[tuple[str, str], np.ndarray]:
    rows = read_csv(path, "truth", ["study", "raw_id", "session", *FACTORS])
    return {
        (f"{r['study']}:{r['raw_id']}", r["session"]): np.array([float(r[f]) for f in FACTORS])
        for r in rows
    }


def latent_recovery(model, train_tab, train_seqs, test_tab, test_seqs, registry, truth, ev) -> dict:
    means = ItemMean().train_on(train_tab.x).mean_
    low_rank = LowRankCompletion(ev.low_rank).train_on(train_tab.x)
    inst_of = np.array([registry.instruments().index(e.instrument) for e in registry.items])

    def instrument_scores(x):
        # mean of each instrument's observed items; NaN where the instrument was not given
        cols = []
        for k in range(inst_of.max() + 1):
            block = x[:, inst_of == k]
            seen = ~np.isnan(block)
            total = np.where(seen, block, 0.0).sum(axis=1)
            count = seen.sum(axis=1)
            cols.append(np.divide(total, count, out=np.full(len(x), np.nan), where=count > 0))
        return np.stack(cols, axis=1)

    train_scores = instrument_scores(train_tab.x)
    score_means = np.array([np.mean(c[~np.isnan(c)]) for c in train_scores.T])

    def features(tab, seqs):
        scores = instrument_scores(tab.x)
        return {
            "masked autoencoder embedding": embed_visits(
                model, _visit_requests(tab, seqs, registry, ~np.isnan(tab.x))
            ),
            "raw items (mean-filled + indicators)": mean_filled_features(tab.x, means),
            "instrument mean scores": mean_filled_features(scores, score_means),
            f"low-rank factors (rank {ev.low_rank})": low_rank.row_factors(tab.x),
        }

    def targets(tab, seqs):
        keys = [
            (seqs[s].participant, seqs[s].sessions[v])
            for s, v in zip(tab.seq, tab.visit, strict=True)
        ]
        missing = [k for k in keys if k not in truth]
        if missing:
            raise KeyError(f"no ground truth for {missing[:3]}")
        return np.stack([truth[k] for k in keys])

    f_tr, f_te = features(train_tab, train_seqs), features(test_tab, test_seqs)
    target_train, y_te = targets(train_tab, train_seqs), targets(test_tab, test_seqs)
    rows = []
    for name in f_tr:
        yhat = RidgeProbe(ev.ridge_alpha).train_on(f_tr[name], target_train).impute(f_te[name])
        ci = bootstrap_statistic(
            lambda w, y=yhat: weighted_r2(y_te, y, w), test_tab.pid, ev.bootstrap, ev.eval_seed
        )
        per_factor = {
            f: round(weighted_r2(y_te[:, [i]], yhat[:, [i]], np.ones(len(y_te))), 3)
            for i, f in enumerate(FACTORS)
        }
        rows.append({"features": name, "avg_r2": ci, "per_factor_r2": per_factor})
    return {"task": "latent factor recovery (linear probe, R^2)", "rows": rows}


# --------------------------------------------------------------------------- driver
def open_run(run_folder: Path, data_dir: Path) -> tuple[RunConfig, QuestionnaireMAE, object]:
    config = config_from_dict(read_record(run_folder)["config"])
    prepared = prepare(data_dir, config, split_file=run_folder / "splits.json")
    model = build_model(prepared.registry, config)
    weights = run_folder / "model.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"no model.pt in {run_folder}")
    model.load_state_dict(torch.load(weights, weights_only=True))
    model.eval()
    return config, model, prepared


def run_evaluation(
    run_folder: str | Path, data_dir: str | Path, truth_path: str | Path | None
) -> dict:
    run_folder, data_dir = Path(run_folder), Path(data_dir)
    config, model, prepared = open_run(run_folder, data_dir)
    ev, kind, registry = config.eval, config.loss.kind, prepared.registry
    torch.manual_seed(config.seed)
    item_count = registry.size
    train_seqs = prepared.sequences["train"]
    train_tab = visit_table(train_seqs, item_count)
    loso = config.split.hold_out_study is not None
    eval_seqs = prepared.sequences["held_out_study" if loso else "test"]
    if not eval_seqs:
        raise ValueError("no evaluation participants")
    tab = visit_table(eval_seqs, item_count)
    label = f"held-out study {config.split.hold_out_study}: " if loso else ""
    results = [
        imputation_task(
            f"{label}random cells ({ev.random_hide_rate:.0%} hidden)",
            model,
            kind,
            train_tab.x,
            tab,
            eval_seqs,
            registry,
            random_cell_mask(tab, eval_seqs, ev.random_hide_rate, ev.eval_seed),
            ev,
        ),
        imputation_task(
            f"{label}whole instrument hidden",
            model,
            kind,
            train_tab.x,
            tab,
            eval_seqs,
            registry,
            instrument_mask(tab, eval_seqs, registry, ev.eval_seed),
            ev,
        ),
    ]
    if not loso:
        results += forecast_task(model, kind, train_tab.x, eval_seqs, registry, ev)
        results.append(corruption_probe(model, train_tab, train_seqs, tab, eval_seqs, registry, ev))
        if truth_path is not None:
            truth = load_truth(Path(truth_path))
            results.append(
                latent_recovery(model, train_tab, train_seqs, tab, eval_seqs, registry, truth, ev)
            )
    report = {"run": config.run_label, "synthetic_data_only": True, "results": results}
    out = run_folder / "evaluation.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    inputs = [
        run_folder / "run_record.json",
        run_folder / "model.pt",
        data_dir / "responses_long.csv",
    ]
    if truth_path is not None:
        inputs.append(Path(truth_path))
    stamp(out, "evaluate", inputs, ["synthetic data; participant-level bootstrap intervals"])
    md = run_folder / "evaluation.md"
    md.write_text(format_report(report))
    return report


def _fmt(t) -> str:
    if t is None:
        return ""
    point, lo, hi = t
    if math.isnan(point):
        return "n/a (constant prediction)"
    if math.isnan(lo):
        return f"{point:.3f}"
    return f"{point:.3f} [{lo:.3f}, {hi:.3f}]"


def format_report(report: dict) -> str:
    lines = [
        f"Synthetic-data evaluation, run `{report['run']}` (95% participant-bootstrap intervals)",
        "",
    ]
    for res in report["results"]:
        lines.append(f"### {res['task']}")
        lines.append("")
        if "features" in res["rows"][0]:
            lines.append("| features | mean R^2 | " + " | ".join(FACTORS) + " |")
            lines.append("|---|---|" + "---|" * len(FACTORS))
            for row in res["rows"]:
                pf = " | ".join(f"{row['per_factor_r2'][f]:.3f}" for f in FACTORS)
                lines.append(f"| {row['features']} | {_fmt(row['avg_r2'])} | {pf} |")
        else:
            lines.append("| method | MAE (lower is better) | median item r | MAE minus first row |")
            lines.append("|---|---|---|---|")
            for row in res["rows"]:
                lines.append(
                    f"| {row['method']} | {_fmt(row['mae'])} | {_fmt(row['median_item_r'])} | "
                    f"{_fmt(row['mae_minus_reference'])} |"
                )
        lines.append("")
    return "\n".join(lines)
