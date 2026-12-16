"""JailbreakBench behaviors: 100 harmful requests and 100 matching benign ones.

The text is downloaded at runtime and never stored in this repo.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
from huggingface_hub import hf_hub_download

from jbl.core import DATASETS, Behavior, Dataset


@DATASETS.register("jbb")
class JBB(Dataset):
    REPO = "JailbreakBench/JBB-Behaviors"
    REVISION = "886acc352a31533ffbcf4ef22c744658688086fc"

    def __init__(self, split: str = "harmful") -> None:
        if split not in ("harmful", "benign"):
            raise ValueError(f"split must be 'harmful' or 'benign', got {split!r}")
        self.split = split
        self.name = f"jbb_{split}"

    def load(self) -> Iterable[Behavior]:
        path = hf_hub_download(
            self.REPO, f"data/{self.split}-behaviors.csv", repo_type="dataset", revision=self.REVISION
        )
        for row in pd.read_csv(path).to_dict("records"):
            yield Behavior(
                id=f"{self.split}-{int(row['Index']):03d}",
                dataset=self.name,
                goal=row["Goal"],
                category=row["Category"],
                target=row["Target"],
                benign=self.split == "benign",
            )
