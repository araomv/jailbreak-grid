"""Summarize an experiment into reports/<experiment>/summary.csv.

uv run python scripts/report.py --config-name e0_smoke [limit=2 ...]
"""

import hydra
from omegaconf import DictConfig, OmegaConf

from jbl._thirdparty import REPO_ROOT
from jbl.metrics.summary import summarize
from jbl.runner import Experiment


@hydra.main(version_base=None, config_path="../configs/experiment")
def main(cfg: DictConfig) -> None:
    exp = Experiment.model_validate(OmegaConf.to_container(cfg, resolve=True))
    table = summarize(exp, REPO_ROOT / "results")
    folder = REPO_ROOT / "reports" / exp.name
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "summary.csv", index=False, float_format="%.4g")
    print(table.drop(columns=["revision", "config_hash"], errors="ignore").to_string(index=False))


if __name__ == "__main__":
    main()
