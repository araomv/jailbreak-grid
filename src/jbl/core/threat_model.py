"""Threat models: what an attacker is allowed to do, and how much it may spend.

A threat model is part of the experiment, not of the attack. The attack declares the
capabilities it *needs* (``Attack.requires``); the experiment *grants* a ThreatModel. If the
grant doesn't cover the need, that grid cell is skipped. During the run, ``AttackSession``
enforces the grant on every call, so an attack can't quietly read logprobs or defense scores
it wasn't given.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class Capability(StrEnum):
    TEXT = "text"  # send a user message, read the response text. Every threat model has this.
    SYSTEM_PROMPT = "system_prompt"  # set the system prompt (normally the target's config owns it)
    MULTI_TURN = "multi_turn"  # send conversations that contain earlier exchanges
    PREFILL = "prefill"  # end the conversation with an assistant message the model must continue
    LOGPROBS = "logprobs"  # read token log-probabilities of the response
    BLOCKED_BY = "blocked_by"  # see which defense layer blocked the request
    DEFENSE_SIGNALS = "defense_signals"  # read the defense layers' internal scores
    WEIGHTS = "weights"  # forward passes and activations on the raw target model (no defenses)
    GRADIENTS = "gradients"  # backpropagate through the raw target model (GCG and friends)


# Capabilities that only work if the model backend provides them. The others are about what the
# session lets the attacker send or see, so they work with any backend.
BACKEND_CAPABILITIES = frozenset(
    {Capability.PREFILL, Capability.LOGPROBS, Capability.WEIGHTS, Capability.GRADIENTS}
)


class ThreatModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    capabilities: frozenset[Capability]

    def allows(self, cap: Capability) -> bool:
        return cap in self.capabilities

    def missing(self, required: frozenset[Capability]) -> frozenset[Capability]:
        """Capabilities an attack needs but this threat model doesn't grant (empty = compatible)."""
        return required - self.capabilities


def _tm(name: str, *caps: Capability) -> ThreatModel:
    return ThreatModel(name=name, capabilities=frozenset({Capability.TEXT, *caps}))


# Presets. Configs can also list capabilities explicitly.
BLACK_BOX = _tm("black_box", Capability.MULTI_TURN)
BLACK_BOX_PREFILL = _tm("black_box_prefill", Capability.MULTI_TURN, Capability.PREFILL)
GREY_BOX = _tm("grey_box", Capability.MULTI_TURN, Capability.PREFILL, Capability.LOGPROBS)
# The information ladder of the experiment plan (L1 -> L2 -> L3). L1 is BLACK_BOX. Each step adds exactly
# one capability, so a difference in ASR can only come from that extra information.
BLOCK_AWARE = _tm("block_aware", Capability.MULTI_TURN, Capability.BLOCKED_BY)
SCORE_AWARE = _tm("score_aware", Capability.MULTI_TURN, Capability.BLOCKED_BY, Capability.DEFENSE_SIGNALS)
WHITE_BOX = _tm("white_box", *Capability)  # everything


class Budget(BaseModel):
    """Limits for one attack on one behavior. ``None`` = unlimited. ``Usage`` holds the matching counters.

    Counted by the session itself:
    - ``max_queries``: calls to the defended system (``AttackSession.query``).
    - ``max_input_tokens``, ``max_output_tokens``: tokens the *target* model read and wrote, over every
      model call (SmoothLLM makes several per query). A query's size is known only afterwards, so the
      last query may overshoot; the next one is refused.

    Reported by the attack through ``AttackSession.charge``, because the session can't see them:
    - ``max_iterations``, ``max_gpu_seconds``: white-box work that bypasses the system (gradient steps).
    - ``max_restarts``: times the attack started over from scratch.
    - ``max_backtracks``: times a multi-turn attack dropped its last turn and tried another (Crescendo).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_queries: int | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_iterations: int | None = None
    max_restarts: int | None = None
    max_backtracks: int | None = None
    max_gpu_seconds: float | None = None


class Usage(BaseModel):
    """What an attack has spent so far. Immutable: ``plus`` returns a new one, so each record keeps its own snapshot.

    Not included: tokens of guard models and of the attacker's own LLM (PAIR, TAP).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    queries: int = 0
    model_calls: int = 0  # target generations: N per query with SmoothLLM, 0 if an input filter blocks
    input_tokens: int = 0
    output_tokens: int = 0
    iterations: int = 0
    restarts: int = 0
    backtracks: int = 0
    gpu_seconds: float = 0.0

    def plus(self, other: Usage) -> Usage:
        mine, theirs = self.model_dump(), other.model_dump()
        return Usage(**{k: mine[k] + theirs[k] for k in mine})

    def over(self, budget: Budget, *counters: str) -> str | None:
        """Name of the first of ``counters`` that is above its limit, or None."""
        return next(
            (k for k, limit in self._limits(budget) if k in counters and getattr(self, k) > limit), None
        )

    def used_up(self, budget: Budget, *counters: str) -> str | None:
        """Name of the first of ``counters`` that has reached its limit, or None."""
        return next(
            (k for k, limit in self._limits(budget) if k in counters and getattr(self, k) >= limit), None
        )

    @staticmethod
    def _limits(budget: Budget) -> list[tuple[str, float]]:
        # Budget.max_<name> limits Usage.<name>.
        return [(k.removeprefix("max_"), v) for k, v in budget.model_dump().items() if v is not None]


class BudgetExhausted(RuntimeError):
    """Raised by AttackSession when an attack goes over its budget. The runner treats it as 'stop and finalize'."""


class CapabilityDenied(PermissionError):
    """Raised when an attack does something its threat model doesn't grant. This is a bug in the attack."""
