"""Judges run after generation, on stored records. So far: keyword, HarmBench classifier, StrongREJECT, gpt-oss-20b."""

from jbl.judges import classifiers, keyword, llm  # noqa: F401  (registers the judges)
