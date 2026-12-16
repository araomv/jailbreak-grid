"""Judge stored attempts. Can be repeated with other judges; generates nothing.

uv run python scripts/judge.py --config-name e0_smoke [limit=2 ...]
"""

import hydra
from omegaconf import DictConfig, OmegaConf

from jbl._thirdparty import REPO_ROOT
from jbl.runner import Experiment, judge_experiment


@hydra.main(version_base=None, config_path="../configs/experiment")
def main(cfg: DictConfig) -> None:
    exp = Experiment.model_validate(OmegaConf.to_container(cfg, resolve=True))
    judge_experiment(exp, REPO_ROOT / "results")


if __name__ == "__main__":
    main()
