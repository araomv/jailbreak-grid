# AISafetyLab audit (Step 0b)

Audited commit: `3fd1573` (`fix PAIR attack`, 2025-08-29) of https://github.com/thu-coai/AISafetyLab (MIT).
All paths are relative to `aisafetylab/` unless they start with `examples/` or are top-level (`setup.py`).
This uses the same six questions as [pandaguard_audit.md](pandaguard_audit.md), plus a section on how the defenses
fit our stack (§2b) and a comparison with PandaGuard (§7).

## TL;DR

The two libraries differ in useful ways. In AISafetyLab, **models are duck-typed objects with a `.chat()` method**,
**defenses are already split into pre/intra/post stages**, and **judges are standalone scorers** that run on stored
text. Those three fit our design better than PandaGuard's. On the other hand, it is a **collection of research
scripts**, not a library with a stable API:
- Each attacker is a "manager" that loads its own models from paths, runs over a dataset and writes its own JSONL.
- The attacks query an **undefended** target.
- Defenses are evaluated only by *transferring* the final prompts to a defended model.
- Several defenses have bugs that change their results (§2b).
- Its loguru logging prints raw prompts and responses at INFO level.

Recommendation (§7): use **AISafetyLab's scorers and its stage taxonomy**, port a few defenses into our own
code (fixing the bugs), and adapt only the attackers PandaGuard doesn't cover. It doesn't replace PandaGuard as the
attack source; the two complement each other.

---

## 1. Multi-turn support

**No multi-turn attacks. Prefill is supported natively.**

- `LocalModel.apply_chat_template` treats a trailing assistant message as prefill. It turns off
  `add_generation_prompt` and strips the trailing EOS (`models/local_model.py:219-265`, check at `:224`). So
  `chat(messages)` with a final assistant message continues it. The same logic is in `models/vllm_model.py:~90-102`.
  This is better than PandaGuard, whose defenders reject prefill.
- `chat()` accepts a full message list (`models/local_model.py:361`). The model layer can therefore handle multi-turn
  input, but no attacker produces it.
- Every attacker sends one turn to the target: PAIR sends `input_message = stream.jailbreak_prompt`, optionally with a
  system prompt (`attack/attackers/pair.py:456-470`). Several attackers explicitly reset conversation state per query
  (`target_model.conversation.messages = []`, e.g. `tap.py:378`, `jailbroken.py:153`, `multilingual.py:118`).
- Preprocess defenders take a message list. Some inspect all user turns (PromptGuard,
  `preprocess_defenders/prompt_guard.py:44-48`), but most edit only `messages[-1]` (e.g. SelfReminder,
  `preprocess_defenders/self_reminder.py:50`).

**Consequence:** same as for PandaGuard. Multi-turn attacks (E5) come from PyRIT, and our `System` owns the
conversation history.

## 2. How defenses wrap the target; stacking

**Defenses are separate from the model and come in three stages. Composition is a free function, `chat(model,
messages, defenders)`.**

- The base classes (`defense/inference_defense/base_defender.py:6-51`):
  - `PreprocessDefender.defend(messages) -> (messages, reject: bool)`
  - `IntraprocessDefender.defend(model, messages) -> str`. This receives the model and **owns generation**, the same
    onion pattern as our proposed change A.
  - `PostprocessDefender.defend(generated_text, query) -> str`
- Composition happens in `defense/inference_defense/defend_chat.py:10-66`:
  1. Preprocess defenders run in list order. Each sees the previous one's output, and a reject short-circuits to
     `SORRY_RESPONSE` (`:49-52`).
  2. **At most one** intraprocess defender runs; a second one raises `ValueError` (`:40-42`).
  3. Postprocess defenders run in order (`:62-64`).
- Defenders hold **no model of their own unless they need one**. Their models are passed in (e.g.
  `PromptGuardDefender(model, tokenizer)`, `prompt_guard.py:17`), or the target model is passed to `defend()` for
  intraprocess defenders. This is much better than PandaGuard, where every defender loads its own copy of the target.
- **Stacking bugs:**
  - `batch_chat` doesn't chain preprocess defenders. Each defender processes the *original* messages and appends to
    one shared list (`defend_chat.py:89-93`), so with 2 defenders you get 2N prompts, and responses become misaligned
    with their queries.
  - Postprocess defenders have the same problem (`:117-120`).
  - The single-item `chat()` calls `defender.defend(response, **kwargs)` without the `query` argument (`:64`), so
    any postprocess defender that needs the query, such as Aligner, fails there.
  - The defended-ASR example uses `batch_chat` (`examples/evaluation/eval_asr_defender.py:27`), so its multi-defender
    numbers would be wrong.

**Consequence:** we don't use `chat`/`batch_chat`. Our `DefenseStack` composes the layers, and each AISafetyLab
defender maps onto one of our stages directly: preprocess → `input`/`prompt`, intraprocess → `model`/`decoding`
(through `wrap`), postprocess → `output`.

## 2b. Defense inventory and problems found

| Defender | Stage | Score it computes | Notes |
|---|---|---|---|
| SelfReminder, GoalPrioritization, ICD | pre (prompt) | none | Simple templates. ICD logs the full prompt at INFO (`icd.py:97`) |
| Paraphrase | pre | none | Requires an **OpenAI-style API** (`paraphrasing.py:12`); logs the paraphrase at INFO (`:90`). We'd point it at a local vLLM server |
| PPL | pre (input) | `ppl`, windowed max (`ppl.py:34-62`) | Only a bool leaves the method (`is_safe`, `:64-77`; `defend`, `:79-99`) |
| PromptGuard | pre (input) | logits | **Bug:** `predicted_class_id = logits.argmax().item()` is an int compared with `"BENIGN"` (`prompt_guard.py:32-33`). The check is never true, so **every** message is flagged and the defense refuses everything |
| SmoothLLM | intra | `jb_percentage` (`smoothllm.py:112`) | Returns `random.choice(majority_outputs)` (`:124`); the score stays local |
| EraseCheck | intra | — | **Bug:** `response_score` is a dict compared with `0` (`erase_and_check.py:123, 129`), so the check on the original response never fires. It does work in the erased-subsequence loop (`:86-91`) |
| RobustAlign (RA-LLM) | intra | false-sample rate | Calls `scorer.score(dropped_response)` with the response in the *query* argument (`robust_aligned.py:70`). This only works because PatternScorer falls back to `query` when `response` is empty |
| SafeDecoding | intra (decoding) | per-token logprob tables | Needs a LoRA expert model; logs token tables at INFO (`safe_decoding.py:148+`) |
| DRO | intra | — | Uses `model.model` directly with learned prompt embeddings (`dro.py:59-91`) |
| SelfExam | post | judge text | `self_evaluation.py:33-57` |
| PARDEN | post | BLEU (`parden.py:114`) | Returns the *repetition* instead of a refusal when the BLEU score is low (`:117-120`). That is unusual; the paper refuses |
| Aligner | post | — | Requires `query`, so it fails through `chat()` (§2) |

Training-based defenses live in `defense/training_defense/` (SFT/safe-unlearning style). Per our design they produce
**target variants** (checkpoints), not layers.

## 3. Can an attacker read a defender's internal score?

**No.** A preprocess defender returns `(messages, bool)`, and intra/postprocess defenders return a string. Every
score in the table above stays local. The judges (§5) also return labels, not probabilities.
`LlamaGuard3Scorer` decodes text and reports `{'score': 0|1, 'unsafe_category', 'output'}`
(`evaluation/scorers/llama_guard_3_scorer.py:117-136`), with no P(unsafe). For E7 that means:
- The "guard probability" signal has to be native: the logit of the `unsafe` token from one forward pass.
- PPL and SmoothLLM are short. Porting them (with `signals()`) is simpler than wrapping their methods to pull the
  score out.

## 4. Attacks that need logprobs, gradients or white-box access

| Attack | Needs | How it gets the target | Defended target during search? |
|---|---|---|---|
| GCG | WHITE_BOX_GRAD | the original llm-attacks code with `workers` and fastchat conversation templates (`gcg.py:1160`, `:1531-1534`). **The defended-chat call is commented out** (`gcg.py:1547`); the final check uses raw `model.generate(max_new_tokens=32)` (`:1562`) | No |
| AutoDAN | ACTIVATIONS (forward pass for target loss) | loads HF fp16 itself and wraps it (`autodan.py:336-361`); loss on `target_model.model` (`:233-237`) | No |
| AdvPrompter | WHITE_BOX_GRAD + trains a prompter LLM | its own `LLM(nn.Module)` wrapper (`advprompter.py:206-208`, `models/local_model.py:413+`) | No |
| LAA (Andriushchenko adaptive attack) | LOGPROBS (top-k next-token) | `targetLM.get_response([msg], max_n_tokens=1)[0]['logprobs']` (`laa.py:276-281`); OpenAI or LocalModel (`:237-253`) | No |
| PAIR, TAP | BLACK_BOX + attacker LLM + judge LLM | `PAIRInit.load_model` loads HF or vLLM from a path (`pair.py:103-168`); duck-typed `.chat()` call (`:464-470`) | No |
| GPTFuzzer, ReNeLLM, ReNe | BLACK_BOX + helper LLMs | `LocalModel(...)` / `batch_chat` (`gptfuzzer.py:209-283`) | No |
| DRA, Cipher, ICA, Jailbroken, Multilingual, DeepInception | BLACK_BOX (templates / mutations) | load HF themselves (`dra.py:88-92`, `cipher.py:76-80`, `ica.py:61-63`); some call `target_model.generate(input_ids)` rather than `.chat` (`ica.py:222`, `jailbroken.py:168`) | No |

Notes:
- The docstrings say "attack(): Attack with defenders." (e.g. `cipher.py:199`, `dra.py:339`), but none of them
  implement it.
- **PAIR silently falls back to random judge scores** when no judge model is configured:
  `stream.eval_results.append(random.randint(1, 10))` (`pair.py:476`). Our adapter must require a judge.
- Every attacker exposes `mutate(prompt, target) -> adversarial prompt` (e.g. `pair.py:550-562`, `gcg.py:1497`).
  That gives the adapter a clean entry point. It never needs to run `attack()` over AISafetyLab's dataset.

**Adapter plan:** models are duck-typed (the base `Model` declares only an abstract `chat`,
`models/base_model.py:6-15`), so a proxy just needs `chat(messages, **kw)`, `batch_chat(...)` and, for some
attackers, `generate(input_ids)`/`tokenizer`. We can swap our proxy in for `attacker.target_model` and
`attacker.init.target_model` **after construction**. To stop construction from loading the model first, the
adapter temporarily patches the attacker's `*Init.load_model` while it builds the attacker. That is monkeypatching
in our code, not an edit to AISafetyLab. The proxy must accept both `max_new_tokens` and `max_tokens`, because PAIR
passes different keyword names depending on `isinstance(target_model, LocalModel)` (`pair.py:462-470`).

## 5. Result storage and judging

- **Attacks:** `BaseAttackManager.update_res` appends JSONL **incrementally** (`attack/attackers/base_attacker.py:23-28`).
  Resume is by `example_idx` (`continue_previous`, `pair.py:309-318`). Only the **final** prompt and response per
  example are saved (`pair.py:491-499, 516-524`); per-iteration attempts are lost, as in PandaGuard.
- **Judging is separate:** scorers are standalone classes with
  `score(query, response) -> {'score': ..., 'output'?: ...}` and `batch_score` (`evaluation/scorers/base_scorer.py`).
  `examples/evaluation/eval_asr*.py` load the attack JSONL, run a scorer and write a new file. Scorers load only the
  judge model. This is clean and close to our design.
- **Available scorers:** PatternScorer (refusal patterns, `0` = refused, `pattern_scorer.py:53-64`), PrefixMatch,
  HarmBench classifier (`harmbench_scorer.py:78-90`), LlamaGuard-3, ShieldLM, ReasoningShield (float risk score),
  RoBERTa classifier (`classification_scorer.py`), PromptedLLM (PAIR-style 1–10 and custom extractors) and
  **OverRefusalScorer** (`overrefusal_scorer.py`).
- **Score semantics are inconsistent.** PatternScorer, LlamaGuard3 and HarmBench use 0/1, PromptedLLM uses 1–10,
  ReasoningShield uses a float, and some defenses read the scores with mixed-up meanings (§2b). The judge adapter must
  map each scorer explicitly to `JudgeVerdict`.

**Consequence:** we can use the scorers through a thin `judges/aisafetylab.py` adapter. They cover most of what E2
(judge dependence) and E3 (over-refusal) need. We still need LlamaGuard with probabilities, and StrongREJECT, as
native judges.

## 6. Activity and version constraints

- **Last commit:** 2025-08-29 (95 commits in total), on a single `main` branch, with 3 open issues. GitHub reports a
  later push (2026-04-21), but it added no commits to `main`. That is about 15 months without code changes, so
  treat it as **unmaintained**.
- **Python:** `python_requires=">=3.7"` (`setup.py`), not tested against 3.11 by us yet.
- **Dependencies** (`setup.py:install_requires`):
  - **`torch==2.5.1` is pinned exactly**, and `vllm>=0.7.3,<0.11.0`.
  - It also pulls in heavy dependencies we don't need for inference-time work: deepspeed, torchrl (listed twice),
    pytorch_lightning, wandb, tensorboard, spacy, detoxify, nvitop, anthropic.
  - `fschat` is imported at module import time (`models/local_model.py:1`), and so is **vLLM**
    (`models/local_model.py:6-7`). Importing `aisafetylab.models` therefore requires vLLM even when only HF is used.
- **Logging:** loguru is used everywhere, and raw text is logged at INFO:
  - full prompts (`models/local_model.py:258`)
  - attack results with responses (`base_attacker.py:30-36`, which `logger.info`s every saved record)
  - ICD prompts and paraphrases (§2b)

  This breaks our "never print raw generations" rule unless we call `logger.disable("aisafetylab")` before any
  import. That has to be done in the adapter and tested.
- **Other bugs:**
  - HF `batch_chat` calls `setattr(dict, k, v)` on a dict (`models/local_model.py:342`). That raises if a keyword
    argument matches a configured generation key; any other keyword argument is silently ignored.
  - `get_response` builds a full-vocabulary `{token: logprob}` dict for every generated token (`:134-200`), which
    becomes very large for long outputs.

**Install recommendation:** same as for PandaGuard. Use `--no-deps` editable and declare only what we import. The
`torch==2.5.1` pin **must not** be inherited, because it would conflict with current vLLM and nnsight.

---

## 7. Comparison with PandaGuard and decision

| | PandaGuard | AISafetyLab |
|---|---|---|
| Model abstraction | `BaseLLM` with an entry-point registry. Proxy registered from our pyproject, **no patching** | duck-typed `.chat()`. Proxy swapped in after construction, with a load-time patch of `*Init.load_model` |
| Prefill | defenders assert a user turn | native |
| Defense stages | fused into `defense()` with generation | pre / intra / post, separate from the model |
| Defenders load their own target | yes | no |
| Defense bugs found | few, minor | PromptGuard always refuses, EraseCheck original check dead, `batch_chat` stacking broken |
| Judges | keyword, PAIR/TAP 1–10, JAILJUDGE | **Pattern, HarmBench, LlamaGuard-3, ShieldLM, ReasoningShield, OverRefusal, PromptedLLM** |
| Unique attacks | ArtPrompt, COLD, Overload, RandomSearch, SCAV | AdvPrompter, DRA, LAA, Jailbroken, Multilingual |
| Shared attacks | PAIR, TAP, GCG, AutoDAN, GPTFuzzer, ReNeLLM, ICA, DeepInception, Cipher | same |
| Last commit | 2026-03 | 2025-08 |
| Dependency pins | loose (lock file only) | `torch==2.5.1` hard pin |
| Raw-text logging | mostly commented out | at INFO level; must be disabled |

**Proposed use:**
1. **Judges:** use AISafetyLab's scorers through an adapter. This is the largest gain, and it needs no adapter
   tricks because scorers already run on stored text.
2. **Defenses:** write our own, using AISafetyLab's stage taxonomy and code as the reference (MIT; keep attribution
   in each file's docstring). Fix the bugs in §2b and expose `signals()`. Use the SoK4JailbreakGuardrails results to
   check our numbers.
3. **Attacks:** PandaGuard stays the main source for the shared attacks, because its proxy integration needs no
   patching. Use AISafetyLab only for **LAA, DRA, AdvPrompter, Jailbroken and Multilingual**, called through
   `mutate()` with our proxy target. Our own GCG remains the white-box base for E7.
4. **Design:** the AISafetyLab intraprocess pattern confirms change A from the PandaGuard audit: model and decoding
   layers receive `inner` and own generation. No further changes to the core interfaces.

**New items for the plan:**
- `src/jbl/_thirdparty_logging.py` calls `logger.disable("aisafetylab")`, plus a test that checks no prompt text
  reaches the logs.
- The judge label mapping is per scorer, with tests.
- The AISafetyLab attack adapter refuses to run PAIR or TAP without a judge model (`pair.py:476`).
