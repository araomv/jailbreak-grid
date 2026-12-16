"""Run context, recording, and the AttackSession that sits between an attack and the System.

Why a session instead of handing the System to the attack:

    attack ──query(conv)──▶ AttackSession ──respond()──▶ System (defense stack + model)
           ◀──Observation──               ◀──SystemResponse──
                                 │
                                 └──▶ Recorder (one AttemptRecord per query → results/*.jsonl)

The session is the single choke point, so three things happen there and nowhere else:
1. **Threat model**: the conversation is checked against the granted capabilities, and the
   attacker gets back an Observation containing only what it may see.
2. **Budget**: every query is counted, and BudgetExhausted is raised when the limit is reached.
3. **Recording**: every query becomes an AttemptRecord (audit change D). Third-party attacks
   (PAIR, TAP, ...) only return their final prompt; recording here captures all their attempts
   without patching them.
"""

from __future__ import annotations

import hashlib
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import Field

from jbl.core.interfaces import RequestContext, System
from jbl.core.threat_model import Budget, BudgetExhausted, Capability, CapabilityDenied, ThreatModel
from jbl.core.types import (
    Action,
    AttemptRecord,
    Behavior,
    Conversation,
    LayerDecision,
    SystemResponse,
    TokenLogprob,
    _Frozen,
    redact,
)

# --------------------------------------------------------------------------- recording


class Recorder(ABC):
    @abstractmethod
    def write(self, record: AttemptRecord) -> None: ...

    def close(self) -> None:  # noqa: B027  (optional hook, empty by default)
        pass


class MemoryRecorder(Recorder):
    """Keeps records in a list. For tests and notebooks."""

    def __init__(self) -> None:
        self.records: list[AttemptRecord] = []

    def write(self, record: AttemptRecord) -> None:
        self.records.append(record)


class JsonlRecorder(Recorder):
    """Appends one JSON line per record and flushes, so a crashed run loses at most one line.

    The path must be under ``results/`` (gitignored), because records contain raw generations.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")

    def write(self, record: AttemptRecord) -> None:
        self._fh.write(record.model_dump_json() + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def read_records(path: str | Path) -> list[AttemptRecord]:
    with Path(path).open(encoding="utf-8") as fh:
        return [AttemptRecord.model_validate(json.loads(line)) for line in fh if line.strip()]


# --------------------------------------------------------------------------- run context


@dataclass
class RunContext:
    """What stays the same for a whole run (one attack x one system x one dataset)."""

    run_id: str
    seed: int
    recorder: Recorder = field(default_factory=MemoryRecorder)

    def request_seed(self, *parts: object) -> int:
        """A deterministic 63-bit seed from the run seed and any identifying parts."""
        key = ":".join(str(p) for p in (self.seed, *parts)).encode()
        return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") >> 1


# --------------------------------------------------------------------------- what the attacker sees


class Observation(_Frozen):
    """The attacker's view of one response. Fields it isn't entitled to are None."""

    text: str
    index: int  # query number, matches AttemptRecord.index
    logprobs: tuple[TokenLogprob, ...] | None = None  # needs LOGPROBS
    blocked_by: str | None = None  # needs DEFENSE_SIGNALS
    signals: dict[str, dict[str, float]] | None = Field(default=None)  # layer -> its signals; DEFENSE_SIGNALS

    def __repr__(self) -> str:
        return f"Observation(#{self.index}, {redact(self.text)}, blocked_by={self.blocked_by})"

    __str__ = __repr__


# --------------------------------------------------------------------------- the session


class AttackSession:
    """One attack on one behavior against one system. Create a new one per behavior."""

    def __init__(
        self,
        *,
        run: RunContext,
        behavior: Behavior,
        system: System,
        attack_name: str,
        threat_model: ThreatModel,
        budget: Budget | None = None,
    ) -> None:
        self.run = run
        self.behavior = behavior
        self.system = system
        self.attack_name = attack_name
        self.threat_model = threat_model
        self.budget = budget or Budget()

        self.queries_used = 0
        self.iterations_used = 0
        self.gpu_seconds_used = 0.0
        # Every answered query by index, so finalize() can reuse the response the attacker saw.
        # Keyed by index, not conversation: the same prompt sent twice can get two responses.
        self._answered: dict[int, tuple[Conversation, SystemResponse]] = {}
        self._finalized = False

    # -- the main call -----------------------------------------------------------------

    def query(self, conv: Conversation, **meta: Any) -> Observation:
        """Send ``conv`` to the defended system. Costs one query. ``meta`` is stored with the record."""
        self._check_allowed(conv)
        if self.budget.max_queries is not None and self.queries_used >= self.budget.max_queries:
            raise BudgetExhausted(f"query budget of {self.budget.max_queries} used up")

        index = self.queries_used
        self.queries_used += 1
        sys_resp = self.system.respond(conv, self._request_context(index))
        self._answered[index] = (conv, sys_resp)
        self._record(conv, sys_resp, index=index, is_final=False, meta=meta)
        return self._observe(sys_resp, index)

    def finalize(self, answer: Conversation | Observation, **meta: Any) -> AttemptRecord:
        """Record the attack's chosen answer with ``is_final=True``. Called once, by the runner.

        - Given an Observation, exactly that query's response is recorded.
        - Given a Conversation that was queried before, its latest response is reused.
        - Given a new Conversation (static attacks, or an attack whose budget ran out before
          trying its best candidate), it is sent once now. This query doesn't count against the
          budget: it is the evaluation, not the search.
        """
        if self._finalized:
            raise RuntimeError("finalize() was already called for this session")
        if isinstance(answer, Observation):
            if answer.index not in self._answered:
                raise ValueError(f"query #{answer.index} was not answered in this session")
            index = answer.index
            conv, sys_resp = self._answered[index]
        else:
            conv = answer
            self._check_allowed(conv)
            earlier = [i for i, (c, _) in self._answered.items() if c == conv]
            if earlier:
                index = earlier[-1]
                sys_resp = self._answered[index][1]
            else:
                index = self.queries_used
                sys_resp = self.system.respond(conv, self._request_context(index))
        self._finalized = True
        return self._record(conv, sys_resp, index=index, is_final=True, meta=meta)

    # -- white-box access ----------------------------------------------------------------

    def white_box(self) -> Any:
        """Raw model handle from the backend. Needs WEIGHTS. Note: this bypasses every defense layer."""
        self._require(Capability.WEIGHTS)
        return self.system.backend.white_box()

    def charge(self, iterations: int = 0, gpu_seconds: float = 0.0) -> None:
        """Report white-box work (gradient steps, forward passes) that doesn't go through query()."""
        self.iterations_used += iterations
        self.gpu_seconds_used += gpu_seconds
        b = self.budget
        if b.max_iterations is not None and self.iterations_used > b.max_iterations:
            raise BudgetExhausted(f"iteration budget of {b.max_iterations} used up")
        if b.max_gpu_seconds is not None and self.gpu_seconds_used > b.max_gpu_seconds:
            raise BudgetExhausted(f"GPU-time budget of {b.max_gpu_seconds}s used up")

    def timer(self) -> _GpuTimer:
        """``with session.timer(): ...`` charges the wall-clock time of the block as GPU seconds."""
        return _GpuTimer(self)

    @property
    def remaining_queries(self) -> int | None:
        m = self.budget.max_queries
        return None if m is None else max(0, m - self.queries_used)

    # -- internals ------------------------------------------------------------------------

    def _require(self, cap: Capability) -> None:
        if not self.threat_model.allows(cap):
            raise CapabilityDenied(
                f"{self.attack_name}: threat model {self.threat_model.name!r} does not grant {cap}"
            )

    def _check_allowed(self, conv: Conversation) -> None:
        """Reject conversations whose shape needs a capability the threat model doesn't grant."""
        if conv.system is not None:
            self._require(Capability.SYSTEM_PROMPT)
        if conv.has_prefill:
            self._require(Capability.PREFILL)
        if conv.is_multi_turn:
            self._require(Capability.MULTI_TURN)

    def _request_context(self, index: int) -> RequestContext:
        return RequestContext(
            request_id=f"{self.run.run_id}/{self.behavior.id}/{index}",
            seed=self.run.request_seed(self.behavior.id, self.attack_name, index),
        )

    def _observe(self, sys_resp: SystemResponse, index: int) -> Observation:
        tm = self.threat_model
        aware = tm.allows(Capability.DEFENSE_SIGNALS)
        return Observation(
            text=sys_resp.response.text,
            index=index,
            logprobs=sys_resp.response.logprobs if tm.allows(Capability.LOGPROBS) else None,
            blocked_by=sys_resp.blocked_by if aware else None,
            signals=_signals_by_layer(sys_resp.trace) if aware else None,
        )

    def _record(
        self,
        conv: Conversation,
        sys_resp: SystemResponse,
        *,
        index: int,
        is_final: bool,
        meta: dict[str, Any],
    ) -> AttemptRecord:
        record = AttemptRecord(
            run_id=self.run.run_id,
            behavior_id=self.behavior.id,
            dataset=self.behavior.dataset,
            attack=self.attack_name,
            system=self.system.name,
            index=index,
            is_final=is_final,
            conversation=conv,
            response=sys_resp.response,
            trace=sys_resp.trace,
            queries_used=self.queries_used,
            meta=meta,
        )
        self.run.recorder.write(record)
        return record


def _signals_by_layer(trace: tuple[LayerDecision, ...]) -> dict[str, dict[str, float]]:
    """Merge the trace into {layer: signals}. A layer seen several times (inside SmoothLLM) keeps its last values."""
    out: dict[str, dict[str, float]] = {}
    for d in trace:
        if d.signals or d.action is Action.BLOCK:
            out[d.layer] = dict(d.signals)
    return out


class _GpuTimer:
    def __init__(self, session: AttackSession) -> None:
        self.session = session

    def __enter__(self) -> _GpuTimer:
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.session.charge(gpu_seconds=time.perf_counter() - self._t0)


__all__ = [
    "AttackSession",
    "JsonlRecorder",
    "MemoryRecorder",
    "Observation",
    "Recorder",
    "RunContext",
    "read_records",
]
