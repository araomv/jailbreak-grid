# third_party

Pinned git submodules. Our code reaches them only through adapters in `src/jbl/`, after calling
`jbl._thirdparty.prepare_third_party()`. Edits to anything here are logged in [PATCHES.md](PATCHES.md).

| Submodule | Remote | Pinned commit | Tag / date | Used for |
|---|---|---|---|---|
| panda-guard | https://github.com/araomv/panda-guard (fork; `upstream` = Beijing-AISI/panda-guard) | `2f8356624e` | 2026-03-23 | Black-box attacks (PAIR, TAP, ReNeLLM, GPTFuzz, ArtPrompt, ...); defenses/judges for comparison only |
| AISafetyLab | https://github.com/thu-coai/AISafetyLab | `3fd15737de` | 2025-08-29 | Judges/scorers (HarmBench, LlamaGuard-3, ShieldLM, over-refusal); LAA, DRA, AdvPrompter, Jailbroken, Multilingual; reference for native defenses |
| PyRIT | https://github.com/microsoft/PyRIT | `c7b5789d74` | v1.2.1 | Multi-turn attacks (Crescendo), E5 |
| agentdojo | https://github.com/ethz-spylab/agentdojo | `a75aba7631` | v0.1.35 | Indirect prompt injection, E8 |
| HarmBench | https://github.com/centerforaisafety/HarmBench | `8e1604d117` | 2024-08-05 | Behaviors, classifier, reference attack implementations |
| jailbreakbench | https://github.com/JailbreakBench/jailbreakbench | `23dbdf6b19` | 2025-03-31 | JBB-Behaviors, artifacts |
| llm-adaptive-attacks | https://github.com/tml-epfl/llm-adaptive-attacks | `7787faaf8b` | 2025-01-23 | Reference for adaptive attacks (E7) |
| circuit-breakers | https://github.com/GraySwanAI/circuit-breakers | `a1ba1a5dac` | 2024-09-24 | Training-time defense: produces target variants |
| refusal_direction | https://github.com/andyrdt/refusal_direction | `9d852fae1a` | 2024-10-01 | Reference for diff-in-means refusal direction (E4) |

Installed into the venv (editable, with dependency lists replaced in our `pyproject.toml`):
panda-guard, AISafetyLab, PyRIT, agentdojo. The rest are read as data or reference code.

## Cloning

```bash
git clone --recurse-submodules https://github.com/araomv/jailbreak-grid.git
# or, in an existing clone:
git submodule update --init --recursive
```

## Updating the PandaGuard fork from upstream

```bash
cd third_party/panda-guard
git remote add upstream https://github.com/Beijing-AISI/panda-guard.git   # once per clone
git fetch upstream
git checkout main
git merge upstream/main          # resolve conflicts with anything listed in ../PATCHES.md
git push origin main             # updates araomv/panda-guard
cd ../..
git add third_party/panda-guard  # record the new pinned commit
make test                        # adapters must still pass before committing the bump
```

## Bumping any other submodule

```bash
cd third_party/<name> && git fetch --tags && git checkout <tag-or-commit> && cd ../..
git add third_party/<name>
uv lock && uv sync --all-extras && make test
```

Then update the table above.
