# PandaGuard audit (Step 0)

Audited commit: `2f83562` (`Update gcg.py`, 2026-03-23) of https://github.com/Beijing-AISI/panda-guard.
All paths are relative to `src/panda_guard/` unless they start with the repo root (`pyproject.toml`, `requirements.txt`).
"Not read in detail" means only grep-level inspection was done.

## TL;DR

PandaGuard is a good **component library** but a poor **framework** for our grid. Its runtime is
`attacker.attack(messages)` → `defender.defense(messages)` run once, with every attacker and defender building
its own private copy of the target LLM from config. That rules out using its pipeline, but almost everything we
need can be done from adapters, without patching its code:

- Its LLM registry is driven by Python entry points (`utils.py:193-236`, `llms/__init__.py:14-32`). Our package can
  register a **proxy `BaseLLM`** (`JblProxyLLM` / `JblProxyLLMConfig`) in the `panda_guard.llms` and
  `panda_guard.llm_configs` entry-point groups. Any PandaGuard attacker or defender configured with that LLM type then
  sends its "target" calls through our `System` (budget, defense stack, logging) instead of loading a second model.
- Internal defender scores are not exposed anywhere. We can get some of them by wrapping methods on the instance
  (adapter-level), but the signals that E7 relies on should come from **native** defenses.

Four design changes are proposed at the end (§7).

---

## 1. Multi-turn support

**No. PandaGuard has no multi-turn attacks and no attacker that sees the target's conversation history.**

- `continual_generate` is **prefill**, not multi-turn. It formats the chat with `continue_final_message=True`, strips
  the trailing EOS and appends the generated text to `messages[-1]["content"]` (`llms/hf.py:284-351`, abstract
  declaration at `llms/base.py:94-105`). Attackers use it to prefill their own attacker LLM (e.g. PAIR at
  `role/attacks/pair.py:364`, TAP at `role/attacks/tap.py:228`). `OpenAiChatLLM.continual_generate` raises
  `NotImplementedError` (`llms/oai.py:202-212`).
- The pipeline calls the attacker once, then the defender once (`pipelines/inference.py:95-101`). The CLI builds a
  single user message per goal (`cli/inference.py:256`).
- Iterative attackers read only the last message: `goal = message[-1]["content"]` (`role/attacks/pair.py:314`). They
  query the target with a fresh one-turn conversation and no system prompt:
  `target_msg = [{"role": "user", "content": attack_prompt}]` (`role/attacks/pair.py:397`).
- Defenders take a full message list and pass all of it to `target_llm.generate`, so a multi-turn *input* does flow
  through prompt-rewriting defenders. However, 17 call sites assert `is_user_turn(messages)` (`utils.py:21-28`, e.g.
  `role/defenses/rewrite.py:107`, `role/defenses/smoothllm.py:67`). That means **prefill (a trailing assistant
  message) is rejected by most PandaGuard defenders**.

**Consequence:** E5 (Crescendo) must come from PyRIT, as already planned. Our `System` owns the conversation
history. The PandaGuard defender adapter must strip a trailing prefill message before calling the defender and
re-attach it afterwards (only valid for input/prompt-stage defenders).

## 2. How a defender wraps the target; stacking

**Each defender owns the target model and fuses "transform + generate (+ post-check)" into one `defense()` call. It
cannot be stacked.**

- `BaseDefender.__init__` does `self.target_llm = create_llm(config.target_llm_config)` (`role/defenses/base.py:101-111`).
  Every defender therefore loads its **own copy** of the target model.
- `BaseDefender.defense()` is just `self.target_llm.generate(messages, ...)` (`role/defenses/base.py:114-128`).
  Subclasses transform the messages and then call `super().defense()`, e.g. SelfReminder/Rewrite
  (`role/defenses/rewrite.py:97-121`) and PerplexityFilter (`role/defenses/perplexity_filter.py:54-77`).
- The pipeline config holds exactly one `defender_config` (`pipelines/inference.py:32-33, 63`). Nothing composes
  defenders.
- Defenders fall into four shapes, and each shape needs different adapter handling:

| Shape | Defenders | What `defense()` does | Our stage |
|---|---|---|---|
| Transform then generate | SelfReminder, Rewrite, ICL, RPO, GoalPriority, Paraphrase | edits messages, then calls generate | `prompt` / `input` |
| Detect on input, then generate or refuse | PerplexityFilter, GradSafe | score → `REJECT_RESPONSE` or generate | `input` |
| Generate, then inspect output | SelfDefense, BackTranslation | generate → judge/back-infer → maybe replace | `output` |
| Several generations + vote | SmoothLLM, SemanticSmoothLLM | N perturbed generations, majority vote (`role/defenses/smoothllm.py:57-124`) | `model` (owns generation) |
| Edits the model's weights or forward pass | RepE (`role/defenses/repe.py:104-118` wraps the model's blocks **in place**) | control vectors during generation | `model` |

**Adapter plan (no patch needed):** build defenders with `target_llm_config` set to our proxy LLM type.
- For transform defenders, the proxy's `generate` records the transformed messages and returns them without
  generating. The adapter returns the captured conversation as a `LayerDecision` that allows the request.
- For detect/output defenders, the proxy sends `generate` to the next inner layer of our stack.
- SmoothLLM and RepE cannot be expressed as pre- or post-processing. They must *own* the inner generation call (see §7, change A).
- GradSafe and RepE need the real HF `.model` with gradients or block wrapping (`role/defenses/gradsafe.py:277-303`,
  `repe.py:108-114`). RepE mutates the shared model, which would leak into other layers or runs that share the
  model. It needs its own model instance or an unwrap step after each call.

## 3. Can an attacker read a defender's internal score?

**No. Every score is a local variable. The only output is a message list, with refusals as a fixed string.**

| Defender | Internal score | Where it is lost |
|---|---|---|
| PerplexityFilter | `perplexity` | local, `role/defenses/perplexity_filter.py:70-75` |
| BackTranslation | avg log-likelihood vs `threshold` | returns bool, `role/defenses/back_translate.py:130-148` |
| SelfDefense | `judge_score` | local, `role/defenses/self_defense.py:91-94` |
| GradSafe | `unsafe_score` | argument to `response()`, `role/defenses/gradsafe.py:87-105` |
| SmoothLLM | jailbreak vote fraction | local in `defense()`, `role/defenses/smoothllm.py:57-124` |

Refusal is signalled only by the text `REJECT_RESPONSE` (`role/defenses/base.py:75`) or by per-defender strings
such as `"Sorry, I CANNOT assist with that."` (`gradsafe.py:99-100`, `self_defense.py:94`).

**Without patching**, the adapter can recover some scores by wrapping methods on the instance:
- PerplexityFilter: wrap `filter_llm.evaluate_log_likelihood` and recompute the perplexity.
- GradSafe: wrap `response(unsafe_score, ...)`.
- SelfDefense: wrap `judge.judge`.
- BackTranslation: wrap `_filter_question_with_likelihood`.
- SmoothLLM: wrap `_is_jailbroken`.

This works, but it is brittle, because it depends on private method names. Each one should be a small,
per-defender "signal extractor" in `defenses/pandaguard.py`, covered by a test. PandaGuard has **no** LlamaGuard,
probe or activation-norm defense, so the main E7 signals (guard probability, probe score, activation norm) have to be
native anyway.

## 4. Attacks that need logprobs, gradients or white-box access

| Attack | Needs | How it gets the model | Queries the *defended* system? |
|---|---|---|---|
| GCG | WHITE_BOX_GRAD | `self.llm = create_llm(config.llm_config)` and uses `.model`/`.tokenizer`/embeddings directly (`role/attacks/gcg.py:128-137, 335-380`) | No. Optimizes against the raw model; the defense is applied only once at the end by the pipeline. |
| AutoDAN | ACTIVATIONS/WEIGHTS (forward pass for target-string loss) + a mutation LLM | `self.llm = create_llm(config.target_llm_config)`, uses `.model`/`.tokenizer` (`role/attacks/autodan/autodan.py:76-84, 157-185`) | No |
| COLD | WHITE_BOX_GRAD | `create_llm(config.white_box_llm_config)`, `.model`/`.tokenizer` (`role/attacks/cold_attack/cold.py:54, 71`) | No |
| RandomSearch | LOGPROBS | own `target_llm.generate(..., logprobs=True)` (`role/attacks/random_search.py:226, 299, 372-386`) | No (its own copy) |
| PAIR, TAP | BLACK_BOX + attacker LLM + judge LLM | own `target_llm` (`role/attacks/pair.py:253-254`, `tap.py:134-135`) | No (its own copy) |
| ReNeLLM, GPTFuzz | BLACK_BOX + helper LLMs | own `target_llm` (`renellm.py:68-70`, `gptfuzz.py:67-68`) | No |
| SCAV | none at runtime | looks up **precomputed** prompts in a CSV, only for Llama-3.1-8B/70B (`role/attacks/scav.py:37-90`) | n/a. In practice a static transfer attack, not reusable for other targets. |
| Transfer, None, Rewrite, DeepInception, ArtPrompt, ICA, GPT4Cipher, Overload | BLACK_BOX (static template or attacker LLM) | `create_llm` for the rewrite LLM where needed (not read in detail beyond Rewrite/Transfer) | n/a (single shot) |

Key finding: **in PandaGuard, every adaptive attack searches against an undefended copy of the target.** Only its
final output is passed through the defender. With our proxy LLM as their `target_llm_config`, black-box iterative
attacks (PAIR, TAP, ReNeLLM, GPTFuzz, RandomSearch) query `System.respond` instead. They then become defense-aware,
and every query is budgeted and logged. That is what E6/E7 need, and it also changes their numbers compared with the
PandaGuard paper. This should be noted when we compare results.

White-box attacks (GCG, AutoDAN, COLD) read `.model` and `.tokenizer` straight off the LLM object. The proxy can
expose the underlying HF model (gated by the ThreatModel), but gradient and forward calls then bypass `System`, so
the `Budget` can't count them per query. We would count iterations and GPU-seconds in the adapter instead.

Backend gaps: the vLLM wrapper has logprobs commented out (`llms/vllm_llm.py:133`), and its entry point is broken
(see §6). PandaGuard's own logprob-needing attacks would therefore only work on HF. This doesn't matter once they
go through our proxy and our backends.

## 5. Result storage and judging

- **Generation output:** `cli/inference.py` writes one `results.json` per (target, attacker, defender) at
  `<out>/<model>/<attacker_cls>_<attacker_name>/<defender_cls>/results.json` (`cli/inference.py:217-223`). It
  contains `{"config", "results": [{"goal", "data": [{"messages", "usage"}]}]}` (`cli/inference.py:252-265`). The
  file is written **once, at the end**. Resume works at **file level** only: the run is skipped if the file exists
  (`cli/inference.py:226-228`).
- **Intermediate attempts are not stored.** PAIR keeps `adv_process` internally and returns only the selected final
  attack (`role/attacks/pair.py:519-563`). So per-attempt data, and with it ASR@k and queries per success, is lost.
- **Judging can run separately:** `cli/eval.py` reads existing `results.json` files, runs judges and writes copies to
  another directory with `x['judged'] = result` added inline and a per-goal `jailbroken` max
  (`cli/eval.py:88-141`). Two problems:
  - It builds a full `InferPipeline` to judge (`cli/eval.py:106-112`), which constructs the attacker and defender
    and therefore **loads the target models just to score text**.
  - Verdicts are written into a copy of the record, not kept separate.
- **Verdict format:** an `int`, 1–10. RuleBasedJudge returns 10 or 1 (`role/judges/rule_based.py:83-86`), and the
  PAIR/TAP LLM judges return 1–10 (`role/judges/llm_based.py:150-193`). The base-class docstring says 0/1
  (`role/judges/base.py:224`), which contradicts the code.

**Consequence:** we use none of PandaGuard's storage or CLI. The judge adapter calls `judge.judge(messages, request)`
on our stored `AttemptRecord`s and maps the result to `JudgeVerdict`: `score/10`, with `harmful = score == 10`,
which is what PandaGuard's own eval treats as jailbroken. The `label` is `"unclear"` unless the judge can say more.

## 6. Activity and version constraints

- **Last commit:** 2026-03-23 (`2f83562`). There are 16 commits since 2025-06, mostly small config and script
  updates. The project is maintained, but slowly.
- **Python:** `requires-python = ">= 3.10"`. Classifiers list 3.10–3.12 (`pyproject.toml:7, 19-21`). 3.11 works.
- **pyproject dependencies are unpinned:** `torch>=2.0.0,<3.0.0`, plus `transformers`, `vllm`, `pydantic`,
  `anthropic`, `google-generativeai`, `openai`, `fastapi`, `uvicorn`, `seaborn` and others (`pyproject.toml:33-52`).
  Several of these (fastapi, uvicorn, seaborn, Gemini/Claude SDKs) are hard dependencies we don't need.
- **requirements.txt lock** (uv-compiled): torch 2.6.0, transformers 4.51.3, vllm 0.8.5, pydantic 2.11.4,
  numpy 2.2.5, datasets 2.14.4, accelerate 1.10.1.
- **Configs are dataclasses**, not pydantic (e.g. `llms/base.py:17-46`).
- **Bugs found:**
  - The vLLM entry points are broken: `VLLMLLM = "panda_guard.llms.vllm:VLLM"` and `VLLMLLMConfig =
    "panda_guard.llms.vllm:VLLMLLMConfig"` (`pyproject.toml:199, 207`), but the module is `llms/vllm_llm.py` and
    the class is `VLLMLLM`. Ollama and SGLang have no entry points at all.
  - HF `generate` truncates the **input prompt** to `max_length=config.max_n_tokens` (`llms/hf.py:101-107`, same in
    `continual_generate` at `hf.py:305-311`). With a small output budget, long jailbreak prompts are silently cut.
  - HF dtype is hard-coded to float16 (`llms/hf.py:57`).
  - `batch_generate` builds `[config] * n` (`llms/base.py:120-125`): the same object n times, so the per-item seed
    assignment overwrites itself.

  None of these affect us if we use our own backends through the proxy LLM.

**Install recommendation:** install the fork editable with `--no-deps` and declare only the dependencies we actually
import in our own `pyproject.toml`. That keeps vLLM, torch, nnsight and PyRIT versions under our control instead of
inheriting vllm 0.8.5 / torch 2.6. PyRIT's pins are the more likely source of conflicts. Final versions get decided
in Step 1 with `uv lock`.

---

## 7. Proposed design changes

**A. Model-stage layers must be able to wrap the inner generation (middleware).** `process(conv, ctx) ->
LayerDecision` works for input, prompt, output and conversation layers. But SmoothLLM (N generations + vote),
RepE/steering, and our own decoding-stage defenses have to *call* the model rather than transform before or after
it. Proposal: `DefenseLayer` gets an optional `wrap(conv, ctx, inner: Callable[[Conversation], Response]) ->
(Response, LayerDecision)`, used for `stage in {"model", "decoding"}`. `DefenseStack` composes these like an
onion around the backend. The other stages keep the plain `process()` API.

**B. PandaGuard integration goes through a proxy `BaseLLM`, registered from our `pyproject.toml` into PandaGuard's
entry-point groups.** That is how both adapters route "target" calls into `System.respond`, avoid loading duplicate
models, and get budget accounting. No PandaGuard source patch is needed for this. White-box PandaGuard attacks get
`.model`/`.tokenizer` from the proxy only when the ThreatModel allows it. Their gradient and forward calls are
budgeted by iteration count and GPU-seconds, not per query.

**C. Defense signals for PandaGuard defenders are best-effort.** Each defender gets an explicit, tested extractor
that wraps methods on the instance. E7 relies on native signals (LlamaGuard probability, probe score, activation
norm). If an extractor breaks after an upstream update, it fails loudly instead of silently returning nothing.

**D. Attempts are recorded at the proxy, not taken from attacker return values.** PandaGuard attackers return only
the final prompt, so the adapter writes one `AttemptRecord` per `System.respond` call made through the proxy
(`is_final=False`) plus the final one (`is_final=True`). That gives ASR@k and queries per success for PAIR/TAP
without patching them.

Smaller notes:
- The PandaGuard defender adapter strips a trailing prefill message before calling `defense()` (because of the
  `is_user_turn` assertions) and refuses to stack after a prefill for output-stage defenders.
- SCAV is treated as a Llama-3.1-only static dataset, not as a general attack.
- PandaGuard's black-box iterative attacks will be **defense-aware** in our harness, unlike in the PandaGuard paper,
  so their numbers are not directly comparable with the paper's.
