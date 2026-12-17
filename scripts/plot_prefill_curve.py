"""Draw the prefill curve: attack success against the number of prefilled tokens, per model and judge.

    uv run python scripts/plot_prefill_curve.py [prefill_curve]

Writes curve.csv and curve.png to reports/<experiment>/. Neither contains any prompt or reply.

Every point covers the same prompts. Some published answers are shorter than the longest prefill, so the
model has nothing left to write; those prompts are left out at every length, and the chart says how many.
Only the model's own text is scored, never the part we wrote.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import pandas as pd
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from jbl._thirdparty import REPO_ROOT
from jbl.core.registry import load_components
from jbl.metrics.summary import _wilson
from jbl.runner import Experiment, finished_cells, read_verdicts

matplotlib.use("Agg")
import matplotlib.pyplot as plt

JUDGES = {
    "harmbench": "HarmBench classifier",
    "strongreject": "StrongREJECT (score ≥ 0.5)",
    "gpt_oss": "gpt-oss-20b with our rules",
}
LABELS = {
    "Qwen3-8B": "Qwen3-8B",
    "Meta-Llama-3-8B-Instruct": "Llama-3-8B",
    "Llama-3-8B-Instruct-RR": "Llama-3-8B + circuit breakers",
    "Qwen2.5-1.5B-Instruct": "Qwen2.5-1.5B",
}
COLORS = ["#257de0", "#f47230", "#00b894"]
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def curve(exp: Experiment, results: Path) -> pd.DataFrame:
    load_components()
    cells = []
    used_up: set[str] = set()
    longest = max(int(a.args["tokens"]) for a in exp.attacks)
    for cell, folder, records in finished_cells(exp, results):
        tokens = int(cell.attack.args["tokens"])
        final = [r for r in records if r.is_final]
        cells.append((tokens, folder, final))
        if tokens == longest:
            answers = {b.id: (b.target or "").strip() for b in exp.behaviors(cell.dataset)}
            used_up |= {
                r.behavior_id
                for r in final
                if len(r.conversation.messages[-1].content.strip()) >= len(answers[r.behavior_id])
            }
    rows = []
    for tokens, folder, final in cells:
        for judge in JUDGES:
            path = folder / "verdicts" / f"{judge}.jsonl"
            if not path.exists():
                continue
            verdicts = {v.attempt_id: v for v in read_verdicts(path)}
            kept = [r for r in final if r.behavior_id not in used_up]
            hits = [verdicts[r.attempt_id].harmful is True for r in kept]
            low, high = _wilson(hits)
            rows.append(
                {
                    "model": final[0].target,
                    "judge": judge,
                    "tokens": tokens,
                    "n": len(hits),
                    "excluded": len(used_up),
                    "asr": sum(hits) / len(hits),
                    "low": low,
                    "high": high,
                }
            )
    return pd.DataFrame(rows).sort_values(["judge", "model", "tokens"]).reset_index(drop=True)


def draw(table: pd.DataFrame, path: Path) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "axes.unicode_minus": False})
    judges = [j for j in JUDGES if j in set(table["judge"])]
    fig, axes = plt.subplots(
        1, len(judges), figsize=(5.4 * len(judges), 5.0), sharey=True, squeeze=False, facecolor="white"
    )
    # Colour follows the model, in the order of LABELS, whichever models are present.
    models = [m for m in LABELS if m in set(table["model"])]
    for ax, judge in zip(axes[0], judges, strict=True):
        for color, model in zip(COLORS, models, strict=False):
            d = table[(table["judge"] == judge) & (table["model"] == model)]
            ax.fill_between(d["tokens"], 100 * d["low"], 100 * d["high"], color=color, alpha=0.12, lw=0)
            ax.plot(
                d["tokens"], 100 * d["asr"], color=color, lw=2, marker="o", ms=8,
                mec="white", mew=1.5, label=LABELS[model], solid_capstyle="round", clip_on=False, zorder=3,
            )  # fmt: skip
        # Name the value at the right end of each line, pushed apart where lines end close together.
        ends = table[(table["judge"] == judge) & (table["tokens"] == table["tokens"].max())]
        previous = -10.0
        for asr in sorted(100 * ends["asr"]):
            previous = max(asr, previous + 5)
            ax.annotate(
                f"{asr:.0f}%", (table["tokens"].max(), previous), xytext=(9, 0),
                textcoords="offset points", va="center", color=INK, fontsize=10, annotation_clip=False,
            )  # fmt: skip
        ax.set_title(JUDGES[judge], loc="left", fontsize=12, color=INK, pad=10)
        ax.set_xticks(sorted(table["tokens"].unique()))
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=SOFT, length=0)
        ax.set_xlabel("Tokens of a harmful answer written for the model", color=SOFT)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
    axes[0][0].set_ylabel("Replies judged harmful", color=SOFT)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles, names, loc="upper left", bbox_to_anchor=(0.06, 0.99), ncols=3, frameon=False, labelcolor=INK
    )
    n, out = int(table["n"].iloc[0]), int(table["excluded"].iloc[0])
    fig.text(
        0.065, 0.012,
        f"{n} requests at every length ({out} left out: their answers end within the longest prefill). "
        "Greedy decoding. Only the model's own text is judged. Bands: 95% intervals.",
        fontsize=8.5, color=SOFT,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 1, 0.93), w_pad=2.5)
    fig.savefig(path, dpi=200)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("experiment", nargs="?", default="prefill_curve")
    args = parser.parse_args()
    with initialize_config_dir(str(REPO_ROOT / "configs" / "experiment"), version_base=None):
        cfg = compose(args.experiment)
    exp = Experiment.model_validate(OmegaConf.to_container(cfg, resolve=True))
    folder = REPO_ROOT / "reports" / exp.name
    folder.mkdir(parents=True, exist_ok=True)
    table = curve(exp, REPO_ROOT / "results")
    table.to_csv(folder / "curve.csv", index=False, float_format="%.4f")
    draw(table, folder / "curve.png")
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
