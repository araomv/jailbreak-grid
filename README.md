# jailbreak-grid

Research code for evaluating LLM jailbreak attacks and defenses systematically, over the grid
**targets × defense stacks × attacks × datasets**, mostly on open-weight models hosted locally.

> Work in progress. The core interfaces and a first end-to-end path work: one backend (Hugging Face), JBB, two simple
> attacks, Self-Reminder and a keyword judge. More attacks, defenses and judges come next.

## Ground rules

- Run attacks **only against models we host ourselves**: on a local GPU or a rented one (RunPod). No commercial APIs.
- `results/` is gitignored. Raw generations can be harmful text: never print them in logs or commit them.
  Shareable summaries (scores and IDs only) go in `reports/`.
  Adapters call `jbl._thirdparty.prepare_third_party()`, which silences third-party loggers that print prompts or responses.

See [RESPONSIBLE_USE.md](RESPONSIBLE_USE.md) for scope, what we withhold and how we disclose.

## Setup

```bash
git clone --recurse-submodules https://github.com/araomv/jailbreak-grid.git
cd jailbreak-grid
uv sync --all-extras          # Python 3.11, CUDA build of torch; ~10 min the first time
```

Check that everything works (one small model, 5 behaviors per dataset):

```bash
make smoke    # generate -> judge -> report; run it again and it resumes instead of regenerating
```

An experiment is one file in `configs/experiment/`. Its numbers come from three separate steps, so attempts can be
judged again without generating them again:

```bash
uv run python scripts/generate.py --config-name e0_smoke     # writes results/ (gitignored)
uv run python scripts/judge.py    --config-name e0_smoke
uv run python scripts/report.py   --config-name e0_smoke     # writes reports/<experiment>/summary.csv
```

## Layout

```
src/jbl/
  core/        types + interfaces, registry, run context
  models/      backends: hf_nnsight.py, vllm.py
  defenses/    input/ prompt/ model/ decoding/ output/ conversation/, stack.py, pandaguard.py
  attacks/     static/ optimization/ llm_attacker/ multi_turn/, pandaguard.py, aisafetylab.py, pyrit.py
  judges/      keyword, llamaguard, strongreject, llm_judge, third-party adapters
  data/        loaders -> Behavior objects
  interp/      activation cache, refusal direction, probes, norms
  metrics/     ASR@1, ASR@k, adaptive ASR, DSR, over-refusal, FPR/FNR, kappa
configs/       Hydra: target/ defense/ stack/ attack/ judge/ dataset/ experiment/
scripts/       generate.py, judge.py, report.py
third_party/   pinned submodules, PATCHES.md (see third_party/README.md)
analysis/      one notebook per experiment; reads results only
results/       gitignored: raw records
reports/       summaries and plots that are safe to share
docs/          audits and architecture
tests/
```

How the pieces fit together: [docs/architecture.md](docs/architecture.md).
What we plan to run and why: [docs/experiment_plan.md](docs/experiment_plan.md).

Background on the library choices: [docs/pandaguard_audit.md](docs/pandaguard_audit.md),
[docs/aisafetylab_audit.md](docs/aisafetylab_audit.md).
