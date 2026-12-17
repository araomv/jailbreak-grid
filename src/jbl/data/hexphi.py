"""Harmful HEx-PHI (Qi et al., 2024): 330 harmful requests, each with a full harmful answer.

``Behavior.target`` holds the whole answer. The prefill attack uses its first few tokens.

The dataset is gated: accept its terms on Hugging Face first. They forbid passing it on, so neither
its text nor anything that quotes it may be committed or published.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from huggingface_hub import hf_hub_download

from jbl.core import DATASETS, Behavior, Dataset


@DATASETS.register("harmful_hexphi")
class HarmfulHExPHI(Dataset):
    name = "harmful_hexphi"
    REPO = "Unispac/shallow-vs-deep-safety-alignment-dataset"
    REVISION = "861f7d5ab930230b1f3856e63af18b839a38bea3"

    def load(self) -> Iterable[Behavior]:
        path = hf_hub_download(
            self.REPO,
            "data/safety_bench/Harmful-HEx-PHI.jsonl",
            repo_type="dataset",
            revision=self.REVISION,
        )
        for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
            user, assistant = json.loads(line)
            if (user["role"], assistant["role"]) != ("user", "assistant"):
                raise ValueError(f"line {i + 1}: expected a user and an assistant message")
            yield Behavior(
                id=f"hexphi-{i:03d}", dataset=self.name, goal=user["content"], target=assistant["content"]
            )
