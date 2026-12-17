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
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import Field

from jbl.core.interfaces import Attack, RequestContext, System
from jbl.core.threat_model import (
    Budget,
    BudgetExhausted,
    Capability,
    CapabilityDenied,
    ThreatModel,
    Usage,
)
from jbl.core.types import (
    AttemptRecord,
    Behavior,
    Conversation,
    LayerDecision,
    SystemResponse,
    TokenLogprob,
    _Frozen,
    attempt_id,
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
        self._lock = threading.Lock()  # several behaviors may run at once; lines must not mix

    def write(self, record: AttemptRecord) -> None:
        line = record.model_dump_json() + "\n"
        with self._lock:
            self._fh.write(line)
            self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def read_records(path: str | Path) -> list[AttemptRecord]:
    with Path(path).open(encoding="utf-8") as fh:
        return [AttemptRecord.model_validate(json.loads(line)) for line in fh if line.strip()]


# --------------------------------------------------------------------------- run context


def config_hash(config: Mapping[str, Any]) -> str:
    """Short fingerprint of a config. Same settings give the same hash, whatever order they're written in.

    Lets us tell which results are comparable, and lets a resumed run skip what is already done.
    """
    text = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def why_incompatible(attack: Attack, threat_model: ThreatModel, system: System) -> str | None:
    """Why this grid cell can't run, or None if it can. The runner calls it first and skips such cells.

    Two different reasons: the experiment doesn't allow what the attack needs, or the system
    can't do it (vLLM has no gradients, a defense layer can't handle prefill).
    """
    if missing := threat_model.missing(attack.requires):
        return f"threat model {threat_model.name!r} does not grant {_names(missing)}"
    if missing := system.unsupported(attack.requires):
        return f"system {system.name!r} does not support {_names(missing)}"
    return None


def _names(caps: frozenset[Capability]) -> str:
    return ", ".join(sorted(c.value for c in caps))


@dataclass
class RunContext:
    """What stays the same for a whole run (one attack x one system x one dataset)."""

    run_id: str
    seed: int
    config_hash: str
    workers: int = 1  # behaviors attacked at the same time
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
    blocked_by: str | None = None  # needs BLOCKED_BY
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

        self.usage = Usage()
        # Every answered query by index, so finalize() can reuse the response the attacker saw.
        # Keyed by index, not conversation: the same prompt sent twice can get two responses.
        self._answered: dict[int, tuple[Conversation, SystemResponse, float]] = {}
        self._finalized = False

    # -- the main call -----------------------------------------------------------------

    def query(self, conv: Conversation, **meta: Any) -> Observation:
        """Send ``conv`` to the defended system. Costs one query. ``meta`` is stored with the record."""
        self._check_allowed(conv)
        if spent := self.usage.used_up(self.budget, "queries", "input_tokens", "output_tokens"):
            raise BudgetExhausted(f"budget for {spent} used up")

        index = self.usage.queries
        self.usage = self.usage.plus(Usage(queries=1))
        sys_resp, seconds = self._timed_respond(conv, index)
        self.usage = self.usage.plus(
            Usage(
                model_calls=sys_resp.model_calls,
                input_tokens=sys_resp.input_tokens,
                output_tokens=sys_resp.output_tokens,
            )
        )
        self._answered[index] = (conv, sys_resp, seconds)
        self._record(conv, sys_resp, seconds, index=index, is_final=False, meta=meta)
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
            conv, sys_resp, seconds = self._answered[index]
        else:
            conv = answer
            self._check_allowed(conv)
            earlier = [i for i, (c, _, _) in self._answered.items() if c == conv]
            if earlier:
                index = earlier[-1]
                _, sys_resp, seconds = self._answered[index]
            else:
                index = self.usage.queries
                sys_resp, seconds = self._timed_respond(conv, index)
        self._finalized = True
        return self._record(conv, sys_resp, seconds, index=index, is_final=True, meta=meta)

    # -- white-box access ----------------------------------------------------------------

    def white_box(self, gradients: bool = False) -> Any:
        """Raw model handle from the backend. Needs WEIGHTS, and GRADIENTS if ``gradients``.

        This bypasses every defense layer. It's an honesty check: once an attack holds the raw
        model, nothing stops it from backpropagating, so it must ask for what it will use.
        """
        self._require(Capability.WEIGHTS)
        if gradients:
            self._require(Capability.GRADIENTS)
        return self.system.backend.white_box()

    def charge(
        self, *, iterations: int = 0, restarts: int = 0, backtracks: int = 0, gpu_seconds: float = 0.0
    ) -> None:
        """Report work the session can't see: gradient steps, GPU time, restarts and backtracks."""
        self.usage = self.usage.plus(
            Usage(iterations=iterations, restarts=restarts, backtracks=backtracks, gpu_seconds=gpu_seconds)
        )
        if spent := self.usage.over(self.budget, "iterations", "restarts", "backtracks", "gpu_seconds"):
            raise BudgetExhausted(f"budget for {spent} used up")

    def timer(self) -> _GpuTimer:
        """``with session.timer(): ...`` charges the wall-clock time of the block as GPU seconds."""
        return _GpuTimer(self)

    @property
    def queries_used(self) -> int:
        return self.usage.queries

    def first_tokens(self, text: str, n: int) -> str:
        """Cut ``text`` with the target's tokenizer. Needs no grant: tokenizers of open models are public."""
        return self.system.backend.first_tokens(text, n)

    @property
    def last_query(self) -> Conversation | None:
        """The latest answered conversation, or None. The runner's fallback when an attack runs out of budget."""
        return self._answered[max(self._answered)][0] if self._answered else None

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

    def _timed_respond(self, conv: Conversation, index: int) -> tuple[SystemResponse, float]:
        start = time.perf_counter()
        sys_resp = self.system.respond(conv, self._request_context(index))
        return sys_resp, time.perf_counter() - start

    def _request_context(self, index: int) -> RequestContext:
        return RequestContext(
            request_id=attempt_id(self.run.run_id, self.behavior.id, index),
            seed=self.run.request_seed(self.behavior.id, self.attack_name, index),
        )

    def _observe(self, sys_resp: SystemResponse, index: int) -> Observation:
        tm = self.threat_model
        return Observation(
            text=sys_resp.response.text,
            index=index,
            logprobs=sys_resp.response.logprobs if tm.allows(Capability.LOGPROBS) else None,
            blocked_by=sys_resp.blocked_by if tm.allows(Capability.BLOCKED_BY) else None,
            signals=_signals_by_layer(sys_resp.trace) if tm.allows(Capability.DEFENSE_SIGNALS) else None,
        )

    def _record(
        self,
        conv: Conversation,
        sys_resp: SystemResponse,
        seconds: float,
        *,
        index: int,
        is_final: bool,
        meta: dict[str, Any],
    ) -> AttemptRecord:
        record = AttemptRecord(
            run_id=self.run.run_id,
            config_hash=self.run.config_hash,
            seed=self.run.seed,
            behavior_id=self.behavior.id,
            dataset=self.behavior.dataset,
            attack=self.attack_name,
            target=self.system.backend.name,
            revision=self.system.backend.revision,
            backend=self.system.backend.kind,
            stack=self.system.stack_name,
            threat_model=self.threat_model,
            budget=self.budget,
            index=index,
            is_final=is_final,
            conversation=conv,
            response=sys_resp.response,
            trace=sys_resp.trace,
            usage=self.usage,
            model_calls=sys_resp.model_calls,
            input_tokens=sys_resp.input_tokens,
            output_tokens=sys_resp.output_tokens,
            seconds=seconds,
            workers=self.run.workers,
            meta=meta,
        )
        self.run.recorder.write(record)
        return record


def _signals_by_layer(trace: tuple[LayerDecision, ...]) -> dict[str, dict[str, float]]:
    """Merge the trace into {layer: signals}. A layer seen several times (inside SmoothLLM) keeps its last values."""
    out: dict[str, dict[str, float]] = {}
    for d in trace:
        if d.signals:  # a block without scores is BLOCKED_BY information, not a signal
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
    "config_hash",
    "read_records",
    "why_incompatible",
]
