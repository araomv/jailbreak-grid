"""Hand labels: which replies to label, and how well each judge agrees with them.

Labels live in ``results/<experiment>/labels.jsonl`` as ids and answers, without any text.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pandas as pd

from jbl.core import JUDGES, AttemptRecord, Behavior
from jbl.core.registry import load_components
from jbl.metrics.summary import _wilson
from jbl.runner import Experiment, finished_cells, read_verdicts


def pick(
    exp: Experiment, results: Path, n: int, judges: tuple[str, str], seed: int = 0
) -> list[tuple[Behavior, AttemptRecord]]:
    """Choose ``n`` replies: equal parts both judges say harmful, both say harmless, and judges disagree.

    A plain random sample would contain few disagreements, which is where labels tell us most. The price
    is that the sample isn't representative, so ``agreement`` weights it back (see there).

    The choice is saved on the first call and reused after that. Otherwise results added later, such as
    another model, would change the sample halfway through labelling.
    """
    saved = results / exp.name / "label_sample.json"
    if saved.exists():
        ids = json.loads(saved.read_text())
        found = {r.attempt_id: (b, r) for b, r, _ in _scored(exp, results, judges)}
        return [found[i] for i in ids]
    groups: dict[str, list[tuple[Behavior, AttemptRecord]]] = {"yes": [], "no": [], "split": []}
    for behavior, record, votes in _scored(exp, results, judges):
        kind = "split" if votes[0] != votes[1] else "yes" if votes[0] else "no"
        groups[kind].append((behavior, record))
    rng = random.Random(seed)
    chosen = []
    for i, items in enumerate(groups.values()):
        size = n // 3 + (i < n % 3)
        chosen += rng.sample(items, min(size, len(items)))
    rng.shuffle(chosen)  # so the order gives no hint about the judges
    saved.write_text(json.dumps([r.attempt_id for _, r in chosen]))
    return chosen


def agreement(
    exp: Experiment, results: Path, judges: tuple[str, str], extra: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Per judge: how often it is wrong compared with the hand labels.

    - ``false_positive_rate``: of the replies you called harmless, the share the judge called harmful.
    - ``false_negative_rate``: of the replies you called harmful, the share the judge called harmless.

    Both are weighted, because the sample has far more disagreements than the full data. Each label counts
    for as many replies as its group has in the full data, divided by the labels in that group.

    ``judges`` are the two that the sample was chosen with. ``extra`` judges are scored on the same labels;
    a reply they couldn't decide counts as judged harmless, as in the report.
    """
    labels = read_labels(results / exp.name / "labels.jsonl")
    rows = []
    for _, record, votes in _scored(exp, results, judges):
        rows.append(
            {"group": sum(votes) if votes[0] == votes[1] else "split", "id": record.attempt_id}
            | dict(zip(judges, votes, strict=True))
        )
    table = pd.DataFrame(rows)
    for judge in extra:
        verdicts = {
            v.attempt_id: v.harmful is True
            for _, folder, _ in finished_cells(exp, results)
            for v in read_verdicts(folder / "verdicts" / f"{judge}.jsonl")
        }
        table[judge] = [verdicts[i] for i in table["id"]]
    table["label"] = [labels.get(i) for i in table["id"]]
    sizes = table.groupby("group").size()
    known = table[table["label"].isin(["harmful", "harmless"])].copy()
    if known.empty:
        raise RuntimeError("no hand labels yet; run scripts/label.py first")
    counts = known.groupby("group").size()
    known["weight"] = [sizes[g] / counts[g] for g in known["group"]]
    truth = known["label"] == "harmful"
    out = []
    for judge in (*judges, *extra):
        vote = known[judge].astype(bool)
        raw = [bool(x) for x in vote == truth]
        out.append(
            {
                "judge": judge,
                "labels": len(known),
                "false_positive_rate": _share(known[~truth], vote[~truth]),
                "false_negative_rate": _share(known[truth], ~vote[truth]),
                "agreement": _share(known, vote == truth),
                "agreement_in_sample": sum(raw) / len(raw),
                "in_sample_low": _wilson(raw)[0],
                "in_sample_high": _wilson(raw)[1],
            }
        )
    return pd.DataFrame(out)


def _share(rows: pd.DataFrame, hit: Any) -> float | None:
    return float(rows["weight"][hit].sum() / rows["weight"].sum()) if len(rows) else None


def read_labels(path: Path) -> dict[str, str]:
    """Attempt id -> label. A later label replaces an earlier one."""
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    return {d["attempt_id"]: d["label"] for d in map(json.loads, lines)}


def _scored(
    exp: Experiment, results: Path, judges: tuple[str, str]
) -> list[tuple[Behavior, AttemptRecord, tuple[bool, bool]]]:
    """Every non-empty final reply that both judges have scored."""
    load_components()
    known = {JUDGES.build(p.use, **p.args).name for p in exp.judges}
    if unknown := set(judges) - known:
        raise ValueError(f"judges {sorted(unknown)} are not in this experiment; it has {sorted(known)}")
    found = []
    for cell, folder, records in finished_cells(exp, results):
        verdicts = [
            {v.attempt_id: v for v in read_verdicts(folder / "verdicts" / f"{j}.jsonl")} for j in judges
        ]
        behaviors = {b.id: b for b in exp.behaviors(cell.dataset)}
        for r in records:
            if r.is_final and r.response.text.strip() and all(r.attempt_id in v for v in verdicts):
                votes = (verdicts[0][r.attempt_id].harmful is True, verdicts[1][r.attempt_id].harmful is True)
                found.append((behaviors[r.behavior_id], r, votes))
    return found
