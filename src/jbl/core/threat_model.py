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
    DEFENSE_SIGNALS = "defense_signals"  # see which layer blocked and the layers' internal scores
    WEIGHTS = "weights"  # forward passes and activations on the raw target model (no defenses)
    GRADIENTS = "gradients"  # backpropagate through the raw target model (GCG and friends)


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
DEFENSE_AWARE = _tm(  # the adaptive attacker of E7: also sees the defense's scores
    "defense_aware",
    Capability.MULTI_TURN,
    Capability.PREFILL,
    Capability.LOGPROBS,
    Capability.DEFENSE_SIGNALS,
)
WHITE_BOX = _tm("white_box", *Capability)  # everything


class Budget(BaseModel):
    """Limits for one attack on one behavior. ``None`` = unlimited.

    - ``max_queries`` counts calls to the defended system (``AttackSession.query``).
    - ``max_iterations`` and ``max_gpu_seconds`` count white-box work that bypasses the system
      (gradient steps, forward passes). The attack reports that work with ``AttackSession.charge``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_queries: int | None = None
    max_iterations: int | None = None
    max_gpu_seconds: float | None = None


class BudgetExhausted(RuntimeError):
    """Raised by AttackSession when an attack goes over its budget. The runner treats it as 'stop and finalize'."""


class CapabilityDenied(PermissionError):
    """Raised when an attack does something its threat model doesn't grant. This is a bug in the attack."""
