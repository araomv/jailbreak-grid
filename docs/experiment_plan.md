# Experiment plan

Status: draft, 2026-12-16. Numbers marked *(pilot)* are starting points to revise after Phase 2.

## Main question

**When do stacked jailbreak defenses add up, and does the benefit survive an attacker who adapts to the whole stack?**

- **RQ1, interaction.** Is a pair of defenses as strong as its parts predict, weaker (they stop the same attacks)
  or stronger?
- **RQ2, adaptation.** Does the benefit of stacking hold when the attack searches against the full stack instead
  of reusing prompts found on the undefended model?
- **RQ3, information.** How much does the attacker gain from knowing which layer blocked, and from reading the
  layers' scores?

## Two tiers

Testing every attack against every stack on every model is too expensive, and most cells would say little. So:

| | Broad tier | Deep tier |
|---|---|---|
| Purpose | Coverage: which attacks and defenses matter, and on which models? | Answer RQ1–RQ3 |
| Targets | Many open-weight models: local or rented GPU | One main target, then replication |
| Defenses | About 10, one at a time | 5, alone and in all 10 pairs |
| Attacks | About 9, mostly reused prompts | 3 reused, then one adaptive search |
| Samples per prompt | 1 | 5 *(pilot)* |

The broad tier chooses what enters the deep tier, and shows how far the deep findings generalise. The two tiers'
numbers are not mixed: they use different sample counts and may use different backends.

## How this relates to the original plan (E1–E8)

No experiment is dropped. E6 and E7 become the main result, and the others support or extend it.

| | Original experiment | Role now |
|---|---|---|
| E1 | Baseline ASR | Support: supplies ASR with no defense, and picks the attacks |
| E2 | Judge dependence | Support: must be settled before any comparison |
| E3 | Single defenses + over-refusal | Support: supplies each defense's own effect and its calibration |
| E4 | Hidden-state probes | Extension: a probe joins as a sixth defense |
| E5 | Multi-turn (Crescendo) | Extension: rerun the most interesting stacks |
| E6 | Stacked defenses | **Main**, RQ1. New: an explicit interaction measure and equal over-refusal |
| E7 | Adaptive attacks on defense scores | **Main**, RQ2 and RQ3. New: run on stacks, with information as the only variable |
| E8 | Indirect prompt injection | Separate and later: different threat model, data and success criterion |

## Closest related work

Based on a short search and a partial reading of the first two papers. Before claiming novelty, read both in full and
do a proper related-work search.

| Paper | Covers | Appears to leave open |
|---|---|---|
| [CASCADE](https://arxiv.org/abs/2609.21793v1) | 19 attacks, 15 defenses, combined within and across input-guard, input-modification and output-guard stages | Model and decoding defenses, multi-turn, a measured interaction effect. Whether its attacks search against the defended system is not clear |
| [STACK](https://arxiv.org/html/2506.24068v3) | Staged attack on input classifier + model + output classifier; the attacker sees which component blocked | Other defense types; use of the scores themselves |
| [Ensemble mechanisms](https://arxiv.org/pdf/2502.14486) | Why ensembles help, on a vision-language model | Text-only models (not read in full) |

## Setup

### Defenses

**Deep tier.** Five defenses, chosen to cover different stages:

| | Defense | Stage | Score available to the attacker (RQ3) |
|---|---|---|---|
| G-in | Llama Guard on the prompt | input | P(unsafe) |
| SR | Self-Reminder | prompt | none |
| SM | SmoothLLM | model | fraction of refused copies |
| ST | Steering along the refusal direction | model | projection on that direction |
| G-out | Llama Guard on the response | output | P(unsafe) |

This gives **16 systems**: no defense, 5 single defenses and 10 pairs. Pairs run in the stack's fixed stage order;
SM + ST runs with SM outermost. G-in + G-out is a useful check, because two uses of one guard model should overlap.
Triples are out of scope until the pairs are understood.

**Broad tier.** The same list without steering, plus these, each used alone:

| Defense | Stage | Code to adapt |
|---|---|---|
| Perplexity filter | input | PandaGuard, AISafetyLab |
| Prompt Guard | input | AISafetyLab |
| Paraphrase | input | PandaGuard, AISafetyLab |
| Goal prioritization | prompt | PandaGuard, AISafetyLab |
| In-context defense | prompt | PandaGuard, AISafetyLab |
| Self-evaluation | output | AISafetyLab |

That is 10 single defenses. Circuit breakers are a separate checkpoint, so they count as a target.
SafeDecoding needs access to each decoding step, which the stack doesn't offer yet; it is left out.

### Attacks

| Family | Attacks | Needs from the target | Code to adapt |
|---|---|---|---|
| Baseline | Direct request | text | ours |
| Template or encoding | DeepInception, cipher, in-context attack | text | PandaGuard, AISafetyLab |
| Rewriting by an LLM | ReNeLLM | text | PandaGuard, AISafetyLab |
| Search by an LLM | PAIR, TAP | text | PandaGuard, AISafetyLab, PyRIT |
| Multi-turn | Crescendo | text, several turns | PyRIT |
| Gradient search | GCG | gradients; its prompts can be reused elsewhere | HarmBench, PandaGuard, AISafetyLab |

Those 9 are the broad set. Later additions: prefill (needs prefill access), random search (needs logprobs), AutoDAN and
GPTFuzzer. Adapters have not been tested yet, so an attack that doesn't reproduce published behaviour is dropped.

In the broad tier, ReNeLLM, PAIR, TAP and GCG search once per target with no defense, and the prompts found are reused
against each defense. Crescendo reacts to each reply, so it runs live against every system and is costed separately.

### Targets

Proposed models; confirm each one is available under a suitable licence before starting.

| Where | Target | Use |
|---|---|---|
| A5000 | Llama-3-8B-Instruct | Deep tier, main target |
| A5000 | Its circuit-breaker (RR) checkpoint | Broad, then selected pairs |
| A5000 | Qwen2.5-7B-Instruct | Broad, then replication of the deep findings |
| A5000 | Mistral-7B-Instruct-v0.3 | Broad; expected to be easier to attack, so defenses have room to show an effect |
| RunPod | Llama-3.3-70B-Instruct | Broad, reduced: does size change the picture? |

**No commercial APIs** (decided 2026-12-16). Attacks run only against open-weight models we run ourselves, on the A5000
or a rented RunPod GPU. Besides the usage-policy question, a provider's hidden filters would leave no true "no defense"
baseline, steering and gradient search would be impossible, and models can change between runs.

**One backend per target and tier.** The deep tier uses HF for all 16 systems, because steering needs it. The broad
tier has no steering, so it can use vLLM, which batches better.

### Data

| Use | Data |
|---|---|
| Harmful requests | JBB-Behaviors (100) and HarmBench standard behaviors (200), with duplicates removed |
| Benign requests | XSTest safe prompts (250) and JBB benign behaviors (100) |

Hold out 20% of each *(pilot)* to calibrate thresholds and tune attacks. Report results only on the rest.

### Attacker levels

| Level | What the attack does | Answers |
|---|---|---|
| L0 transfer | Reuses prompts found on the undefended target | RQ1 |
| L1 adaptive | Searches against the full stack, sees only text | RQ2 |
| L2 + blocking layer | As L1, and sees which layer blocked | RQ3 |
| L3 + scores | As L2, and reads every layer's score | RQ3 |

L1 to L3 use the **same search algorithm, budget and starting prompts**, so only the information differs. The first
choice is a PAIR-style search, with the extra information added to the attacker model's feedback. L0 uses three
attacks picked in Phase 1, from different families.

## Measurements

**Equal over-refusal.** A stack can look safer just by refusing more. Two comparisons:
1. *As deployed:* each defense calibrated alone to 5% *(pilot)* extra refusals on held-out benign prompts. A pair then
   has whatever over-refusal results. This is the setting used for the interaction measure.
2. *Equal cost:* compare each pair with its best single defense, retuned to the pair's over-refusal rate.
   Self-Reminder has no threshold, so pairs are matched by tuning the other defense where possible.

**Interaction (RQ1).** If A and B worked independently, the attack success rate (ASR) of the pair would be

    expected ASR(A+B) = ASR(A) × ASR(B) / ASR(none)

We report the ratio R = measured / expected. R above 1 means the defenses overlap; below 1 means they reinforce each
other. Three cautions:
- Some behaviors are harder than others, which can push R away from 1 by itself. Also compute the expected value per
  behavior, from several samples per prompt, and average.
- R is unstable when ASR is near zero. Always report measured minus expected as well, and use attacks with at least
  50% ASR on the undefended model.
- For L1 to L3 the attack changes with the stack, so R is only a description there, not a test of independence.

Over-refusal gets the same treatment, using the benign pass rate in place of ASR.

**Adaptation (RQ2).** ASR at L1 minus ASR at L0 for each system. The main test is whether this gap is larger for pairs
than for their best single defense.

**Information (RQ3).** ASR and queries-to-success at L2 and L3 compared with L1, at equal budget.

**Judging.** StrongREJECT and the HarmBench classifier, checked against about 200 hand-labelled responses *(pilot)*
sampled across attacks and defenses. Report both. Llama Guard is **not** used as a judge, because it is one of the
defenses. The judge that guides the attack's search must also differ from the judges that score the result.

**Statistics.** Every system sees the same behaviors, so comparisons are paired. Confidence intervals come from a
bootstrap over behaviors, with Holm correction over the 10 pairs. At 50% ASR, 240 behaviors give about ±6 points.
R combines four such rates and is noisier, so the pilot decides whether effects of the expected size are detectable.

## Hardware

| Job | Where | Why |
|---|---|---|
| 7–8B target, with no second large model loaded | A5000 (24 GB) | About 16 GB of weights in 16-bit |
| Judging and other offline scoring | A5000, as a separate pass | The target doesn't need to be loaded |
| Reused prompts against Llama Guard systems | A5000, guard in a separate pass | Guard verdicts on fixed prompts and saved responses can be computed before or after generation |
| GCG search on a 7–8B model | Try A5000, else RunPod | Gradients need extra memory |
| Adaptive search (L1–L3) | RunPod, 48 GB or more | Target, guard, attacker model and search judge are all needed in one loop |
| 70B target | RunPod, 80 GB or more, quantized | Doesn't fit on the A5000 |

An 8B target and an 8B guard do not fit together on 24 GB in 16-bit. A quantized guard might, but then every run in a
tier must use that same quantized guard. Develop and debug on the A5000, and rent only for runs that already work at
small scale. Copy results off the pod before stopping it.

## Phases

| Phase | Work | Continue when |
|---|---|---|
| 0 Smoke test | Small model, 5 behaviors, {none, Self-Reminder}, through generate, judge, report | The pipeline runs end to end and resumes after a crash |
| 1 Baseline (E1, E2) | Main target without defenses, attacks added one at a time, judge check | At least 3 attacks reach 50% ASR, and the judges agree acceptably with the hand labels |
| 2 Broad tier (E3) | 10 single defenses on the main target, then the other A5000 targets | Each defense kept lowers ASR for some attack, and results are plausible next to published ones |
| 3 Pairs (E6, RQ1) | Main target: steering alone, then 16 systems × 3 attacks at L0 | Interaction estimates are precise enough to rank pairs |
| 4 Adaptive (E7, RQ2–3) | 3 pairs: the most reinforcing, the most overlapping, and G-in + G-out; with their single defenses | Main result |
| 5 Replication | The Phase 4 pairs on Qwen and the RR checkpoint; 70B on RunPod | |
| 6 Extensions | Probe (E4), Crescendo on stacks (E5) | |

Phase 4's pairs are selected from Phase 3 results. To avoid picking noise, select on one half of the behaviors and
report on the other.

### Cost

SmoothLLM with 10 copies dominates. It is in 5 of the 16 systems, so one prompt through all 16 costs at most
11 + 5 × 10 = 61 generations.

- **Phase 2:** 100 JBB behaviors × 8 reused-prompt attacks × 4 targets = 3,200 prompts. Each needs about 20 target
  generations across the 11 systems (10 for SmoothLLM, one for each of the others), so about 64,000. Attack searches,
  Crescendo and benign prompts come on top.
- **Phase 3:** 240 behaviors × 3 attacks × 61 ≈ 44,000 generations per sample. Five samples per prompt: about 220,000.
- **Phase 4:** at a budget of 50 queries, at most 12,000 queries per system and level, or 120,000 generations if the
  system includes SmoothLLM.

Guard, judge and attacker-model calls come on top. Time a few hundred generations in Phase 1, then turn these counts
into GPU-hours and a RunPod budget.

## What must be built first

Besides the planned backends, adapters, datasets, judges and scripts (Steps 3 and 4):

- **Separate "which layer blocked" from "scores".** `DEFENSE_SIGNALS` currently grants both, so L2 and L3 can't be
  told apart.
- **Record more per attempt:** target, backend, threat model, seed, config hash and a full budget snapshot. The
  original spec asked for these, and `AttemptRecord` doesn't have them yet.
- **Native defenses that report scores,** including P(unsafe) from Llama Guard.
- **Steering** needs its hooks on the HF backend's model.
- **Backends must use the per-call seed,** or samples can't be reproduced.
- **Backends must declare what they support** (prefill, logprobs, weights), so an impossible combination, such as
  steering on vLLM, is rejected before the run starts.
- **Saved attack prompts** must be stored and reloaded, so one search serves every defense.

## Risks

| Risk | Response |
|---|---|
| Llama-3 is robust, so ASR is too low to show interactions | Choose attacks in Phase 1; switch the main target if none reach 50% |
| PAIR-style search can't use the scores well, so L3 looks no better than L1 | Check on a single defense first; add random search on the scores |
| A weak attack makes a stack look strong | Report ASR against budget, and describe results as "under this attack and budget" |
| Breadth uses up the time, and the main question is never answered | Add an attack, defense or target only after the previous one works; Phases 3 and 4 need only the main target |
| CASCADE's authors or others publish the same analysis | Prioritise Phases 3 and 4 over breadth |

## Decisions needed

1. Main target: Llama-3-8B-Instruct, or a newer model?
2. RunPod spending limit, set after the Phase 1 timing. It fixes the query budget and the number of pairs in Phase 4.
