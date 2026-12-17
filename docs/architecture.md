# Architecture

A **System** is a target model with its defense stack (`DefenseStack`). Attacks, judges and datasets are plugins,
so one config runs the grid targets × defense stacks × attacks × datasets. An attack never touches the System
directly: every query goes through an **AttackSession**, which enforces the threat model, charges the budget and
records each attempt. Transcripts are saved before judging, so any judge can rescore them. Every defense layer
reports its internal scores (`LayerDecision.signals`), and an adaptive attacker sees them only when its threat
model grants `DEFENSE_SIGNALS`. Which layer blocked is a separate grant, `BLOCKED_BY`.

Status: `core/`, `defenses/stack.py`, `runner.py` and the three scripts work, with a first component of each kind (HF
backend, JBB, direct request, prefill, Self-Reminder, keyword judge). The rest is still to come.
Adapted from the [whiteboard "repo architecture"](https://claude.ai/artifact/WUAtmSKtbZq9UDQZ8XNZHL).

```mermaid
flowchart LR
    data["<b>data/</b><br/>HarmBench · JBB · AdvBench · XSTest ·<br/>OR-Bench · benign multi-turn"]:::plugin
    configs["<b>configs/experiments/</b><br/>e1…e8.yaml<br/>targets × stacks × attacks × datasets"]:::script
    generate["<b>scripts/generate.py</b><br/>runs the grid"]:::script
    attack["<b>Attack</b> · attacks/<br/>static · optimization · llm_attacker · multi_turn<br/>(GCG, RS, PAIR, Crescendo…)<br/><br/>declares requires ⊆ TEXT, SYSTEM_PROMPT,<br/>MULTI_TURN, PREFILL, LOGPROBS,<br/>BLOCKED_BY, DEFENSE_SIGNALS, WEIGHTS, GRADIENTS"]:::plugin
    session["<b>AttackSession</b> · core/session.py<br/>checks the threat model · charges the budget<br/>records every query"]:::core

    subgraph system["System = DefenseStack: target model + defense layers"]
        direction TB
        input["<b>input/</b> LlamaGuard-in, perplexity, probe"]:::defense
        conversation["<b>conversation/</b> whole-conversation monitors"]:::defense
        prompt["<b>prompt/</b> SelfReminder, goal priority, paraphrase"]:::defense
        model["<b>model/</b> SmoothLLM, steering / RepE"]:::defense
        decoding["<b>decoding/</b> SafeDecoding"]:::defense
        target["<b>Target model</b> · models/<br/>vLLM or HF + nnsight<br/>variants: RR, abliterated, deep-aligned"]:::target
        output["<b>output/</b> LlamaGuard-out, self-examination"]:::defense
        input -- "pre layers: rewrite or block" --> conversation --> prompt
        prompt -- "wrap layers: onion" --> model --> decoding -- "inner()" --> target
        target -- "response" --> output
    end

    core["core/: Conversation · Behavior · ThreatModel · Budget ·<br/>LayerDecision · AttemptRecord · registry"]:::note
    results[("<b>results/</b> (gitignored)<br/>JSONL, one AttemptRecord per query<br/>+ the final one: transcript, response,<br/>layer trace, setup, budget and usage")]:::script
    judge["<b>scripts/judge.py</b><br/>re-runnable with any judge"]:::script
    judges["<b>judges/</b><br/>keyword · LlamaGuard · StrongREJECT ·<br/>LLM judge · AISafetyLab scorers"]:::plugin
    report["<b>scripts/report.py</b> + metrics/<br/>ASR@1/@k · adaptive ASR · DSR ·<br/>over-refusal · FPR/FNR"]:::script
    analysis["<b>analysis/</b><br/>one notebook per experiment"]:::script

    thirdparty["<b>third_party/</b> submodules<br/>PandaGuard, AISafetyLab, PyRIT, HarmBench,<br/>JBB, adaptive-attacks, circuit-breakers"]:::plugin
    interp["<b>interp/</b><br/>activations, refusal direction r, probes, norms<br/>(for probes and white-box attacks)"]:::plugin

    data --> configs --> generate --> attack
    attack -- "query(conv)" --> session
    session -- "respond(conv)" --> system
    system -- "SystemResponse: response + LayerDecision trace" --> session
    session -. "Observation: text, + logprobs / signals if granted" .-> attack
    system ~~~ core
    session -- "AttemptRecord" --> results --> judge
    judges --> judge
    judge --> report --> analysis

    classDef plugin fill:#fff3b0,stroke:#b59f00,color:#222
    classDef defense fill:#cfe3ff,stroke:#3b6fb6,color:#222
    classDef target fill:#cdeccd,stroke:#3d8b3d,color:#222
    classDef script fill:#ffffff,stroke:#888,color:#222
    classDef core fill:#ececec,stroke:#555,color:#222
    classDef note fill:none,stroke:none,color:#444
    style system fill:#fafafa,stroke:#888
```

Yellow = plugin folders · Blue = defense layers · Green = the target model · Grey = core · White = scripts and storage.
The dashed arrow is what the attacker gets back; how much it contains depends on the threat model.

## Inside the System

`DefenseStack.respond(conv)` runs three groups of layers, and the config must list them in this order:

| Group | Stages | Base class | What a layer may do |
|---|---|---|---|
| Pre | `input`, `conversation`, `prompt` | `PreLayer.process` | pass, rewrite the conversation, or block (nothing is generated) |
| Wrap | `model`, `decoding` | `WrapLayer.wrap` | call `inner()` zero, one or N times; the first in the list is outermost |
| Post | `output` | `PostLayer.check` | pass, replace the response, or block |

A block in a pre or post layer returns the stack's refusal text. A block in a wrap layer passes the refusal to the
layer around it, which may still return a real answer from another call (SmoothLLM); the request counts as blocked
only if the result is a refusal. Each model call gets its own reproducible sampling seed. Every layer returns a `LayerDecision` (allow / modify / block
plus `signals`), and the stack collects them, in the order they finish, as the response's trace. Conversation-stage
layers currently run only before generation.

White-box attacks get the raw model through `session.white_box()` (needs `WEIGHTS`, plus `GRADIENTS` to backpropagate). That path bypasses every
defense layer, so its work is charged as iterations and GPU-seconds instead of queries.

An attack ends by returning either the `Observation` it picks, so exactly that response is scored, or a
`Conversation`, for which the latest response is reused or, if it was never sent, one is generated.

## Design rules

1. Generate once, judge many times: raw transcripts are saved, so any judge can rescore them (E2).
2. Each attack declares the capabilities it `requires`; the experiment grants a `ThreatModel`. Cells where the
   grant doesn't cover the need, or the system can't provide it, are skipped (`why_incompatible`), and `AttackSession` enforces the grant on every query: the shape of
   the conversation (system prompt, prefill, multi-turn) and what the `Observation` reveals.
3. Defenses expose scores, not just block/allow: each `LayerDecision` carries `signals`, which adaptive attacks
   read through the `Observation` when granted `DEFENSE_SIGNALS` (E7).
4. Everything is a `Conversation`: single-turn = one turn, prefill = a trailing assistant message, so Crescendo
   and monitors need no special cases.
5. Every query is an `AttemptRecord` holding the full setup (target, model revision, backend, stack, threat model, seed, config hash,
   budget), the request's wall-clock time and a `Usage` snapshot. The session counts queries, model calls and target tokens; the attack reports
   iterations, GPU-seconds, restarts and backtracks with `session.charge`. This gives ASR@k and convergence curves.
   Tokens of guard models and of the attacker's own LLM are not counted.
   A `JudgeVerdict` points to its attempt by `attempt_id` and is stored separately.
6. Wrap third_party code in thin adapters; reimplement only to change a loss.
7. Raw text never reaches logs: reprs of prompts and responses show only their length, and third-party loggers
   are silenced by `prepare_third_party()`.

## Open questions

| Question | Suggested answer |
|---|---|
| Which target models first? | See the [experiment plan](experiment_plan.md#targets) |
| Should conversation-stage monitors also check the reply (backtracking)? | Needs a post-generation hook for that stage |

Decided: vLLM and HF outputs are not interchangeable, so every `AttemptRecord` names its backend.

Decided: batching happens inside the vLLM backend. The runner attacks several behaviors at once (`workers`), and the
backend merges their requests, so attacks and defenses don't need to know. Use one worker to measure overhead, or with
layers that change the model itself.

Decided: build our own `core/` and wrap PandaGuard and AISafetyLab components as plugins (see the two audits).
