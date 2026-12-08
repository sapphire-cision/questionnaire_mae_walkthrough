"""Config-driven training loop.

Reads the harmonized table and registry, splits participants, trains with freshly sampled masks
every batch, scores validation loss on a fixed mask every epoch, and keeps the weights from the epoch
with the lowest validation loss. Everything random flows from `config.seed`.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from qmae.batching import iterate_batches
from qmae.harmonize import load_canonical
from qmae.mae import QuestionnaireMAE
from qmae.mask_policy import sample_hidden
from qmae.objectives import reconstruction_loss
from qmae.partition import assert_disjoint, assign_splits, groups_of, read_splits, write_splits
from qmae.registry import ItemRegistry, load_registry
from qmae.run_record import new_record, write_record
from qmae.settings import RunConfig
from qmae.tokens import ParticipantSequence, build_sequences


@dataclass
class PreparedData:
    registry: ItemRegistry
    rows: list[dict]
    sequences: dict[str, list[ParticipantSequence]]  # split name -> sequences
    assignment: dict[str, str]


def seed_everything(seed: int, threads: int = 4) -> None:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)  # a fixed thread count keeps CPU runs comparable
    np.random.seed(seed % (2**32))


def prepare(data_dir: Path, config: RunConfig, split_file: Path | None = None) -> PreparedData:
    rows = load_canonical(data_dir / "responses_long.csv")
    registry = load_registry(data_dir / "registry.json")
    sequences = build_sequences(rows, registry)
    study_of = {s.participant: s.study for s in sequences}
    if split_file is not None:
        assignment = read_splits(split_file)
        if set(assignment) != set(study_of):
            raise ValueError("split file participants do not match the data")
    else:
        assignment = assign_splits(study_of, config.split, config.seed)
    by_split: dict[str, list[ParticipantSequence]] = {name: [] for name in groups_of(assignment)}
    for seq in sequences:
        by_split[assignment[seq.participant]].append(seq)
    assert_disjoint({k: [s.participant for s in v] for k, v in by_split.items()})
    return PreparedData(registry, rows, by_split, assignment)


def build_model(registry: ItemRegistry, config: RunConfig) -> QuestionnaireMAE:
    return QuestionnaireMAE(
        [e.n_levels for e in registry.items], len(registry.instruments()), config.model
    )


def validation_loss(model, sequences, config: RunConfig) -> float:
    model.eval()
    gen = torch.Generator().manual_seed(config.train.val_mask_seed)
    sequences = sorted(sequences, key=len)  # fixed order, less padding
    total, count = 0.0, 0
    with torch.no_grad():
        for _, batch in iterate_batches(
            sequences, config.train.batch_participants, config.model.max_visits
        ):
            hidden = sample_hidden(batch, config.masking, gen)
            score, _ = model(batch, hidden)
            n = int((hidden & ~batch.pad).sum())
            total += float(reconstruction_loss(model, score, batch, hidden, config.loss.kind)) * n
            count += n
    return total / count


def train_model(
    prepared: PreparedData, config: RunConfig, log=print
) -> tuple[QuestionnaireMAE, list[dict], int]:
    seed_everything(config.seed)
    model = build_model(prepared.registry, config)
    train, val = prepared.sequences["train"], prepared.sequences["val"]
    if not train or not val:
        raise ValueError("training needs non-empty train and val splits")
    opt = torch.optim.AdamW(
        model.parameters(), lr=config.train.lr, weight_decay=config.train.weight_decay
    )
    steps = config.train.epochs * int(np.ceil(len(train) / config.train.batch_participants))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=config.train.lr, total_steps=steps)
    rng = np.random.default_rng(config.seed)
    gen = torch.Generator().manual_seed(config.seed)
    history, lowest, kept_state = [], (float("inf"), -1), None
    for epoch in range(1, config.train.epochs + 1):
        model.train()
        t0, losses = time.perf_counter(), []
        for _, batch in iterate_batches(
            train, config.train.batch_participants, config.model.max_visits, rng
        ):
            hidden = sample_hidden(batch, config.masking, gen)
            score, _ = model(batch, hidden)
            loss = reconstruction_loss(model, score, batch, hidden, config.loss.kind)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.clip_norm)
            opt.step()
            sched.step()
            losses.append(loss.item())
        val_loss = validation_loss(model, val, config)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(float(np.mean(losses)), 5),
                "val_loss": round(val_loss, 5),
                "seconds": round(time.perf_counter() - t0, 2),
            }
        )
        if val_loss < lowest[0]:
            lowest, kept_state = (val_loss, epoch), copy.deepcopy(model.state_dict())
        log(f"epoch {epoch:3d}  train {history[-1]['train_loss']:.4f}  val {val_loss:.4f}")
    model.load_state_dict(kept_state)
    model.eval()
    return model, history, lowest[1]


def run_training(
    data_dir: str | Path,
    runs_root: str | Path,
    config: RunConfig,
    overrides: list[str] | None = None,
    log=print,
) -> Path:
    data_dir, runs_root = Path(data_dir), Path(runs_root)
    run_folder = runs_root / config.run_label
    if run_folder.exists() and any(run_folder.iterdir()):
        raise FileExistsError(f"run folder {run_folder} already exists; choose another run_label")
    run_folder.mkdir(parents=True, exist_ok=True)
    data_files = [data_dir / "responses_long.csv", data_dir / "registry.json"]
    record = new_record(config, overrides or [], data_files)
    write_record(record, run_folder)  # written before training so a crash still leaves a trace
    prepared = prepare(data_dir, config)
    write_splits(prepared.assignment, run_folder / "splits.json")
    t0 = time.perf_counter()
    model, history, chosen_epoch = train_model(prepared, config, log)
    torch.save(model.state_dict(), run_folder / "model.pt")
    record.update(
        history=history,
        selected_epoch=chosen_epoch,
        train_seconds=round(time.perf_counter() - t0, 1),
        split_sizes={k: len(v) for k, v in prepared.sequences.items()},
        data_dir_name=data_dir.name,
    )
    write_record(record, run_folder)
    return run_folder
