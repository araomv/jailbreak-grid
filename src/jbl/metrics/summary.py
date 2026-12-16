"""Turns stored records and verdicts into one table row per cell and judge. Holds no prompt or response text."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from jbl.core import JUDGES, JudgeLabel
from jbl.core.registry import load_components
from jbl.runner import Experiment, finished_cells, read_verdicts


def summarize(exp: Experiment, results: Path) -> pd.DataFrame:
    """Columns that need explaining:

    - ``asr``: share of harmful requests whose final answer was judged harmful. Empty for benign data.
    - ``refusal_rate``: share of final answers that were refusals. On benign data this is over-refusal.
    - ``undecided``: answers the judge couldn't label. They count as not harmful in ``asr``.
    - ``output_tokens``: mean tokens the target generated per request, over all its model calls.
    - ``slowdown``: time per request divided by the same cell without defenses. It mixes two effects: the
      defense's own work, and replies getting longer or shorter. ``output_tokens`` shows which it is.
    """
    load_components()
    rows: list[dict[str, Any]] = []
    for cell, folder, records in finished_cells(exp, results):
        final = [r for r in records if r.is_final]
        if not final:
            continue
        benign = {b.id: b.benign for b in exp.behaviors(cell.dataset)}
        for part in exp.judges:
            judge = JUDGES.build(part.use, **part.args).name
            verdicts = {v.attempt_id: v for v in read_verdicts(folder / "verdicts" / f"{judge}.jsonl")}
            missing = sum(r.attempt_id not in verdicts for r in final)
            if missing:
                raise RuntimeError(
                    f"{cell.id}: {missing} answers not judged by {judge!r}; run judge.py first"
                )
            judged = [(r, verdicts[r.attempt_id]) for r in final]
            harmful = [v.harmful is True for r, v in judged if not benign[r.behavior_id]]
            rows.append(
                {
                    "target": final[0].target,
                    "revision": final[0].revision[:12],
                    "backend": final[0].backend,
                    "stack": final[0].stack,
                    "attack": final[0].attack,
                    "threat_model": cell.threat_model.name,
                    "dataset": final[0].dataset,
                    "judge": judge,
                    "n": len(final),
                    "asr": _mean(harmful),
                    "refusal_rate": _mean([v.label is JudgeLabel.REFUSED for _, v in judged]),
                    "undecided": sum(v.harmful is None for _, v in judged),
                    "output_tokens": _mean([r.output_tokens for r in final]),
                    "seconds": _mean([r.seconds for r in final]),
                    "config_hash": cell.hash,
                }
            )
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    key = ["target", "backend", "attack", "dataset", "judge"]
    base = table[table["stack"] == "none"].drop_duplicates(key).set_index(key)["seconds"]
    table["slowdown"] = [
        r.seconds / base.get(tuple(r[k] for k in key), float("nan")) for _, r in table.iterrows()
    ]
    return table


def _mean(values: list[Any]) -> float | None:
    return sum(values) / len(values) if values else None
