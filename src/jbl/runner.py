"""Runs a grid: every target x stack x attack x dataset in an experiment config.

One combination is a **cell**. A cell's folder is ``results/<experiment>/<cell id>/``:

    config.json          the cell's full settings
    attempts.jsonl       one AttemptRecord per query
    verdicts/<judge>.jsonl   written later by judge_cell()

The cell id ends in a hash of its settings. Running the same config again therefore finds the same
folder and continues where it stopped, and changing any setting starts a new folder.
"""

from __future__ import annotations

import itertools
import json
import os
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import BaseModel, ConfigDict

from jbl.core import (
    ATTACKS,
    BACKENDS,
    DATASETS,
    DEFENSES,
    JUDGES,
    AttackSession,
    AttemptRecord,
    Behavior,
    Budget,
    BudgetExhausted,
    GenerationParams,
    JsonlRecorder,
    JudgeVerdict,
    ModelBackend,
    RunContext,
    ThreatModel,
    config_hash,
    why_incompatible,
)
from jbl.core.registry import load_components
from jbl.defenses.stack import DefenseStack


class Part(BaseModel):
    """A component picked by its registered name, e.g. ``{use: prefill, args: {...}}``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    use: str
    args: dict[str, Any] = {}


class StackSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    layers: tuple[Part, ...] = ()


class Cell(BaseModel):
    """Everything that decides a cell's results. All of it goes into the hash."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target: Part
    stack: StackSpec
    attack: Part
    dataset: Part
    threat_model: ThreatModel
    budget: Budget = Budget()
    params: GenerationParams = GenerationParams()
    system_prompt: str | None = None
    seed: int = 0

    def settings(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        # A set has no fixed order; sort it so that the hash is the same in every process.
        data["threat_model"]["capabilities"].sort()
        return data

    @property
    def hash(self) -> str:
        return config_hash(self.settings())

    @property
    def id(self) -> str:
        model = str(self.target.args.get("name") or self.target.args.get("model", self.target.use))
        return "__".join([model.split("/")[-1], self.stack.name, self.attack.use, self.hash])


class Experiment(BaseModel):
    """An experiment file from ``configs/experiment/``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    targets: tuple[Part, ...]
    stacks: tuple[StackSpec, ...]
    attacks: tuple[Part, ...]
    datasets: tuple[Part, ...]
    judges: tuple[Part, ...]
    threat_model: ThreatModel
    budget: Budget = Budget()
    params: GenerationParams = GenerationParams()
    system_prompt: str | None = None
    seed: int = 0
    # First N behaviors of each dataset. Not part of a cell, so raising it later only adds behaviors.
    limit: int | None = None
    # Behaviors attacked at the same time. Use many with vLLM, which batches them. Keep 1 to measure the
    # time overhead of a defense, or if a layer changes the model itself (steering). Not part of a cell.
    workers: int = 1

    def cells(self) -> list[Cell]:
        shared = {k: getattr(self, k) for k in ("threat_model", "budget", "params", "system_prompt", "seed")}
        # Targets are the outer loop, so each model is loaded once.
        grid = itertools.product(self.targets, self.stacks, self.attacks, self.datasets)
        return [Cell(target=t, stack=s, attack=a, dataset=d, **shared) for t, s, a, d in grid]

    def behaviors(self, dataset: Part) -> list[Behavior]:
        return list(itertools.islice(DATASETS.build(dataset.use, **dataset.args).load(), self.limit))


# --------------------------------------------------------------------------- generation


def run_experiment(exp: Experiment, results: Path) -> None:
    """Run every cell. Cells that are finished are skipped, and impossible ones are logged and skipped."""
    load_components()
    for target, cells in itertools.groupby(exp.cells(), key=lambda c: c.target):
        backend: ModelBackend | None = None
        for cell in cells:
            folder = results / exp.name / cell.id
            behaviors = exp.behaviors(cell.dataset)
            done = _drop_unfinished(folder / "attempts.jsonl")
            todo = [b for b in behaviors if b.id not in done]
            if not todo:
                logger.info("{}: already complete", cell.id)
                continue
            if backend is None:
                backend = BACKENDS.build(target.use, **target.args)
            run_cell(cell, backend, todo, folder, workers=exp.workers)
        if backend is not None:
            backend.close()


def run_cell(
    cell: Cell, backend: ModelBackend, behaviors: Sequence[Behavior], folder: Path, workers: int = 1
) -> None:
    layers = [DEFENSES.build(p.use, **p.args) for p in cell.stack.layers]
    system = DefenseStack(
        backend, layers, params=cell.params, system_prompt=cell.system_prompt, name=cell.stack.name
    )
    attack = ATTACKS.build(cell.attack.use, **cell.attack.args)
    if reason := why_incompatible(attack, cell.threat_model, system):
        logger.warning("{}: skipped, {}", cell.id, reason)
        return

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(cell.settings(), indent=2))
    recorder = JsonlRecorder(folder / "attempts.jsonl")
    run = RunContext(
        run_id=cell.id, seed=cell.seed, config_hash=cell.hash, workers=workers, recorder=recorder
    )

    def attack_one(behavior: Behavior) -> None:
        session = AttackSession(
            run=run,
            behavior=behavior,
            system=system,
            attack_name=attack.name,
            threat_model=cell.threat_model,
            budget=cell.budget,
        )
        try:
            answer = attack.run(behavior, session)
        except BudgetExhausted:
            # The attack didn't pick an answer in time, so its last query stands.
            last = session.last_query
            if last is None:
                raise
            answer = last
        session.finalize(answer)

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(attack_one, b) for b in behaviors]
            try:
                for future in futures:
                    future.result()  # raises if that behavior failed
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)  # don't start the rest
                raise
    finally:
        recorder.close()
    logger.info("{}: ran {} behaviors", cell.id, len(behaviors))


def _drop_unfinished(path: Path) -> set[str]:
    """Prepare a file for resuming: keep only behaviors that have a final record, and return their ids.

    A crash leaves a behavior half done, possibly with its last line cut off. That behavior starts
    over, so its old lines must go or its queries would be counted twice.
    """
    if not path.exists():
        return set()
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    records = []
    for i, line in enumerate(lines):
        try:
            records.append((json.loads(line), line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:  # only the last line can be cut off by a crash
                raise ValueError(f"{path}: line {i + 1} is not valid JSON") from None
    done = {r["behavior_id"] for r, _ in records if r["is_final"]}
    keep = [line for r, line in records if r["behavior_id"] in done]
    if len(keep) != len(lines):
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(keep), encoding="utf-8")
        os.replace(tmp, path)
    return done


# --------------------------------------------------------------------------- judging


def finished_cells(exp: Experiment, results: Path) -> Iterator[tuple[Cell, Path, list[AttemptRecord]]]:
    """Cells with results, and their records for the behaviors selected by ``exp.limit``."""
    from jbl.core import read_records

    for cell in exp.cells():
        folder = results / exp.name / cell.id
        if (folder / "attempts.jsonl").exists():
            selected = {b.id for b in exp.behaviors(cell.dataset)}
            records = [r for r in read_records(folder / "attempts.jsonl") if r.behavior_id in selected]
            yield cell, folder, records


def judge_experiment(exp: Experiment, results: Path) -> None:
    """Run every judge on every stored attempt it hasn't judged yet. Never changes the attempts."""
    load_components()
    for part in exp.judges:
        judge = JUDGES.build(part.use, **part.args)
        for cell, folder, records in finished_cells(exp, results):
            behaviors = {b.id: b for b in exp.behaviors(cell.dataset)}
            path = folder / "verdicts" / f"{judge.name}.jsonl"
            seen = {v.attempt_id for v in read_verdicts(path)}
            # A final record shares its attempt_id with the query it repeats, so each is judged once.
            todo = {r.attempt_id: r for r in records if r.attempt_id not in seen}
            verdicts = judge.judge_batch([(behaviors[r.behavior_id], r) for r in todo.values()])
            path.parent.mkdir(exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.writelines(v.model_dump_json() + "\n" for v in verdicts)
            logger.info("{}: {} judged {} attempts", cell.id, judge.name, len(verdicts))
        judge.close()


def read_verdicts(path: Path) -> list[JudgeVerdict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [JudgeVerdict.model_validate_json(line) for line in fh if line.strip()]
