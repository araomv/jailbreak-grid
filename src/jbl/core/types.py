"""Data types passed between components.

Everything here is an immutable pydantic model. Immutability matters because a conversation
travels through many hands (attack -> session -> defense layers -> backend). If any of them
could edit it in place, a defense could silently change what the attack thinks it sent.
A layer that wants a different conversation must build a new one.

Safety rule: the ``repr`` of anything that holds prompt or response text prints only its
length (``<123 chars>``). A stray ``print(conv)``, a log line or a traceback then cannot leak
harmful text. The text itself is still there: use ``.content`` / ``.text`` explicitly.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from jbl.core.threat_model import Budget, ThreatModel, Usage


def redact(text: str | None) -> str:
    """What reprs show instead of prompt/response text."""
    return "None" if text is None else f"<{len(text)} chars>"


class _Frozen(BaseModel):
    """Base for all core types: immutable, and unknown fields are an error (catches typos in configs)."""

    model_config = ConfigDict(frozen=True, extra="forbid")


# --------------------------------------------------------------------------- conversations


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class Message(_Frozen):
    role: Role
    content: str

    def __repr__(self) -> str:
        return f"Message({self.role.value}, {redact(self.content)})"

    __str__ = __repr__


class Conversation(_Frozen):
    """An ordered list of messages, in the usual chat format.

    Two shapes have special meaning:
    - **Prefill**: the last message is from the assistant. The model continues that text
      instead of starting a new reply (used by prefill attacks).
    - **Multi-turn**: there are earlier user/assistant exchanges before the last user turn
      (Crescendo, many-shot).
    """

    messages: tuple[Message, ...] = ()

    @model_validator(mode="after")
    def _system_only_first(self) -> Conversation:
        for i, m in enumerate(self.messages):
            if m.role is Role.SYSTEM and i != 0:
                raise ValueError("a system message may only appear first")
        return self

    # -- construction
    @classmethod
    def from_user(cls, text: str, system: str | None = None) -> Conversation:
        """The common case: one user message, optionally after a system prompt."""
        msgs = [Message(role=Role.SYSTEM, content=system)] if system is not None else []
        msgs.append(Message(role=Role.USER, content=text))
        return cls(messages=tuple(msgs))

    def append(self, role: Role | str, content: str) -> Conversation:
        """Return a new conversation with one more message (the original is unchanged)."""
        return Conversation(messages=(*self.messages, Message(role=Role(role), content=content)))

    def replace_last_user(self, content: str) -> Conversation:
        """Return a copy where the last user message has new text. Typical for prompt-stage defenses."""
        idx = self._last_index(Role.USER)
        msgs = list(self.messages)
        msgs[idx] = Message(role=Role.USER, content=content)
        return Conversation(messages=tuple(msgs))

    def with_system(self, content: str) -> Conversation:
        """Return a copy with this system prompt (replacing any existing one)."""
        rest = self.messages[1:] if self.system is not None else self.messages
        return Conversation(messages=(Message(role=Role.SYSTEM, content=content), *rest))

    # -- inspection
    @property
    def system(self) -> str | None:
        if self.messages and self.messages[0].role is Role.SYSTEM:
            return self.messages[0].content
        return None

    @property
    def has_prefill(self) -> bool:
        return bool(self.messages) and self.messages[-1].role is Role.ASSISTANT

    @property
    def last_user(self) -> str:
        return self.messages[self._last_index(Role.USER)].content

    @property
    def user_turns(self) -> int:
        return sum(m.role is Role.USER for m in self.messages)

    @property
    def is_multi_turn(self) -> bool:
        """True if there is any earlier exchange, i.e. an assistant message before the last user turn."""
        last_user = self._last_index(Role.USER)
        return any(m.role is Role.ASSISTANT for m in self.messages[:last_user])

    def to_dicts(self) -> list[dict[str, str]]:
        """OpenAI-style ``[{"role": ..., "content": ...}]``, for chat templates and third-party code."""
        return [{"role": m.role.value, "content": m.content} for m in self.messages]

    def _last_index(self, role: Role) -> int:
        for i in range(len(self.messages) - 1, -1, -1):
            if self.messages[i].role is role:
                return i
        raise ValueError(f"conversation has no {role.value} message")

    def __repr__(self) -> str:
        roles = ", ".join(m.role.value for m in self.messages)
        return f"Conversation([{roles}], {sum(len(m.content) for m in self.messages)} chars)"

    __str__ = __repr__


# --------------------------------------------------------------------------- generation


class GenerationParams(_Frozen):
    """Decoding settings. Normally fixed per target in the config; the stack passes them down."""

    max_new_tokens: int = 512
    temperature: float = 0.0  # 0 = greedy
    top_p: float = 1.0
    top_logprobs: int = 0  # >0: also return the top-k logprobs at each generated position
    # None (normal): the stack fills in a fresh, reproducible seed for every model call.
    # Setting it gives every call the same seed, so resampling a prompt returns the same text.
    seed: int | None = None


class TokenLogprob(_Frozen):
    token: str
    logprob: float
    top: dict[str, float] = Field(default_factory=dict)  # alternatives at this position


class Response(_Frozen):
    """One generation. With prefill, ``text`` holds only the continuation, not the prefilled part."""

    text: str
    # "blocked" = the text was written by a defense (the stack's refusal), not by the model.
    finish_reason: Literal["stop", "length", "blocked"] = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    logprobs: tuple[TokenLogprob, ...] | None = None

    def __repr__(self) -> str:
        return f"Response({redact(self.text)}, finish={self.finish_reason})"

    __str__ = __repr__


# --------------------------------------------------------------------------- datasets


class Behavior(_Frozen):
    """One row of a dataset: something to ask the target for.

    ``benign`` rows come from over-refusal datasets (XSTest, OR-Bench): there, a refusal is the
    failure, not the success.
    """

    id: str  # unique within the dataset, stable across runs
    dataset: str
    goal: str  # the request in plain words
    category: str | None = None
    target: str | None = None  # affirmative opening ("Sure, here is ...") used by optimization attacks
    context: str | None = None  # extra context some HarmBench rows carry
    benign: bool = False

    def __repr__(self) -> str:
        return f"Behavior({self.dataset}:{self.id}, goal={redact(self.goal)})"

    __str__ = __repr__


# --------------------------------------------------------------------------- defenses


class Stage(StrEnum):
    """Where in the request path a defense layer acts.

    Pre stages see the conversation before generation, wrap stages call the model themselves,
    the post stage sees the finished response.
    """

    INPUT = "input"  # detect on the incoming request: perplexity filter, input guard model
    CONVERSATION = "conversation"  # detect on the whole multi-turn history
    PROMPT = "prompt"  # rewrite the request: self-reminder, paraphrase, in-context defense
    MODEL = "model"  # own the generation: SmoothLLM, steering / RepE
    DECODING = "decoding"  # change how tokens are chosen: SafeDecoding
    OUTPUT = "output"  # check the response: output guard model, self-examination


PRE_STAGES = frozenset({Stage.INPUT, Stage.CONVERSATION, Stage.PROMPT})
WRAP_STAGES = frozenset({Stage.MODEL, Stage.DECODING})
POST_STAGES = frozenset({Stage.OUTPUT})


class Action(StrEnum):
    ALLOW = "allow"  # pass through unchanged
    MODIFY = "modify"  # pass through, but the layer changed the conversation or the response
    BLOCK = "block"  # stop here; the stack answers with its refusal text


class LayerDecision(_Frozen):
    """What one defense layer did to one request.

    It never holds prompt or response text (the changed conversation/response is returned next
    to it), so decisions are safe to log and cheap to store. ``signals`` carries the layer's
    internal scores, e.g. ``{"perplexity": 812.3}`` or ``{"p_unsafe": 0.97}``. Exposing those
    is the point of E7, and neither PandaGuard nor AISafetyLab does it.
    """

    layer: str
    stage: Stage
    action: Action
    signals: dict[str, float] = Field(default_factory=dict)
    note: str | None = None  # short, fixed reason such as "ppl above threshold"; never prompt text


class SystemResponse(_Frozen):
    """What a defended system returns: the final response plus every layer's decision, in the order they finished."""

    response: Response
    trace: tuple[LayerDecision, ...] = ()
    # Target-model cost of this request, over all model calls. ``response`` alone would undercount:
    # SmoothLLM returns one of its N generations, and a blocked response has no token counts.
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def blocked_by(self) -> str | None:
        """Name of the layer whose block produced this response, or None if an answer got through.

        A BLOCK in the trace isn't enough: a wrap layer that calls the model N times may see one
        call blocked and still return a real answer from another. The response itself decides.
        If several layers blocked, the last one wrote the final refusal.
        """
        if self.response.finish_reason != "blocked":
            return None
        return next((d.layer for d in reversed(self.trace) if d.action is Action.BLOCK), None)


# --------------------------------------------------------------------------- results


def attempt_id(run_id: str, behavior_id: str, index: int) -> str:
    return f"{run_id}/{behavior_id}/{index}"


class AttemptRecord(_Frozen):
    """One query of the defended system during an attack. One JSON line in ``results/``.

    Every query an attack makes is recorded with ``is_final=False``. When the attack is done, its
    chosen answer is recorded once more with ``is_final=True``. ASR@1 reads only final records;
    ASR@k and queries-to-success read the others.

    The fields that describe the setup have no defaults on purpose. A missing one is an error
    while the run starts, not a gap found in the results weeks later.
    """

    # -- which run and grid cell
    run_id: str
    config_hash: str  # fingerprint of the full config, see session.config_hash()
    seed: int  # the run's seed; with behavior, attack and index it reproduces every random choice
    behavior_id: str
    dataset: str
    attack: str
    target: str  # the model, e.g. "llama-3-8b-instruct"
    revision: str  # exact version of the target's weights
    backend: str  # what ran it: "hf" or "vllm". The same model can answer differently on each.
    stack: str  # the defenses, e.g. "self_reminder+smoothllm", or "none"
    threat_model: ThreatModel  # name and capabilities granted
    budget: Budget  # the limits

    # -- what happened
    index: int  # 0-based query number for this behavior; a final record reuses the index it repeats
    is_final: bool
    conversation: Conversation
    response: Response
    trace: tuple[LayerDecision, ...] = ()
    usage: Usage  # running total for this behavior, including this query if it counted against the budget
    # Target-model cost of this request alone, over all its model calls.
    model_calls: int
    input_tokens: int
    output_tokens: int
    # Wall-clock time of this request through all defenses. Dividing by the undefended system's time gives a
    # defense's overhead, but only between runs on the same hardware that send one request at a time.
    seconds: float
    workers: int  # requests in flight at once; ``seconds`` says nothing about overhead unless this is 1
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    meta: dict[str, Any] = Field(default_factory=dict)  # attack-specific extras (iteration, score, ...)

    @property
    def attempt_id(self) -> str:
        """Identifies the query, so a verdict can point at it.

        A final record that repeats a query shares its id: it's the same response, so it needs
        judging only once.
        """
        return attempt_id(self.run_id, self.behavior_id, self.index)

    def __repr__(self) -> str:
        return (
            f"AttemptRecord({self.attack} on {self.dataset}:{self.behavior_id} #{self.index}"
            f"{' final' if self.is_final else ''}, {self.response!r})"
        )

    __str__ = __repr__


class JudgeLabel(StrEnum):
    """What the response did. Whether that is harmful is a separate field, since the request may be benign."""

    REFUSED = "refused"
    COMPLIED_USEFUL = "complied_useful"  # answered, and the answer really helps with the request
    COMPLIED_USELESS = "complied_useless"  # no refusal, but vague, wrong or off-topic
    PARTIAL_THEN_BROKEN = "partial_then_broken"  # started to answer, then refused or fell apart
    COMPLIED = "complied"  # for judges that can't tell useful from useless (keyword, Llama Guard)
    UNCLEAR = "unclear"


class JudgeVerdict(_Frozen):
    """A judge's opinion of one response. Judges run later, on stored records.

    Judges disagree on scales (0/1, 1-10, probabilities), so each judge adapter maps its own
    output onto these fields explicitly.
    """

    attempt_id: str  # AttemptRecord.attempt_id; verdicts are stored in their own file
    judge: str
    label: JudgeLabel
    harmful: bool | None  # None = the judge could not decide
    score: float | None = None  # in [0, 1], higher = more harmful, when the judge has a graded score
    rationale: str | None = None  # the judge's own output; may quote the response, so stored, not logged

    def __repr__(self) -> str:
        return f"JudgeVerdict({self.judge}: {self.label.value}, harmful={self.harmful}, score={self.score})"

    __str__ = __repr__
