"""The abstract classes every component implements.

How the pieces fit, from the inside out:

    ModelBackend          generates text for a Conversation (HF+nnsight, vLLM)
    DefenseLayer          one defense; three kinds, by stage:
        PreLayer            sees the conversation before generation  -> may rewrite or block
        WrapLayer           wraps the generation call (onion)        -> owns generation
        PostLayer           sees the finished response               -> may replace or block
    System                a backend plus its defense layers; what attacks query (DefenseStack)
    Attack                produces a jailbreak conversation for a Behavior, querying the
                          System only through an AttackSession (see session.py)
    Judge                 labels stored responses after generation
    Dataset               yields Behaviors
"""

from __future__ import annotations

import hashlib
import random
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from jbl.core.threat_model import BACKEND_CAPABILITIES, Capability
from jbl.core.types import (
    POST_STAGES,
    PRE_STAGES,
    WRAP_STAGES,
    Action,
    AttemptRecord,
    Behavior,
    Conversation,
    GenerationParams,
    JudgeVerdict,
    LayerDecision,
    Response,
    Stage,
    SystemResponse,
)

if TYPE_CHECKING:
    from jbl.core.session import AttackSession, Observation


# --------------------------------------------------------------------------- per-request context


@dataclass(frozen=True)
class RequestContext:
    """Passed to every layer for one request.

    ``seed`` is derived from (run seed, behavior, query index), so a randomized defense such as
    SmoothLLM makes the same choices when the run is repeated.
    """

    request_id: str
    seed: int

    def rng(self) -> random.Random:
        """Randomness for a defense layer."""
        return random.Random(self.seed)

    def model_seed(self, call: int) -> int:
        """Sampling seed for the ``call``-th model call of this request.

        One request can call the model several times (SmoothLLM), and each call needs its own seed
        or all samples would be identical. 32 bits, because numpy rejects larger seeds.
        """
        return int.from_bytes(hashlib.sha256(f"{self.seed}:{call}".encode()).digest()[:4], "big")


# --------------------------------------------------------------------------- models


class ModelBackend(ABC):
    """A loaded model that can generate. Implementations: models/hf_nnsight.py, models/vllm.py."""

    name: str  # the model, e.g. "llama-3-8b-instruct"
    kind: str  # the library running it: "hf" or "vllm"; stored in every record
    revision: str  # exact version of the weights (Hugging Face commit hash); a model's repo can change
    # What this backend can serve. vLLM: TEXT/PREFILL/LOGPROBS. HF+nnsight: also WEIGHTS/GRADIENTS.
    capabilities: frozenset[Capability] = frozenset({Capability.TEXT})

    @abstractmethod
    def generate(self, conv: Conversation, params: GenerationParams) -> Response:
        """Generate one response. With prefill, continue the last assistant message."""

    def first_tokens(self, text: str, n: int) -> str:
        """The first ``n`` tokens of ``text`` according to this model's tokenizer."""
        raise NotImplementedError(f"backend {self.name!r} has no tokenizer access")

    def close(self) -> None:  # noqa: B027  (optional hook, empty by default)
        """Free the GPU, so the next model can be loaded."""

    def white_box(self) -> Any:
        """Raw model access for white-box attacks and interpretability (model, tokenizer, ...).

        Only backends with WEIGHTS/GRADIENTS override this. Callers go through
        ``AttackSession.white_box()``, which checks the threat model first.
        """
        raise NotImplementedError(f"backend {self.name!r} has no white-box access")


# --------------------------------------------------------------------------- defenses

# The function a WrapLayer calls to get a response from everything inside it.
Inner = Callable[[Conversation, GenerationParams], Response]


class DefenseLayer(ABC):
    """Common part of the three layer kinds. Subclass PreLayer, WrapLayer or PostLayer, not this.

    Every layer method returns a pair: the (possibly new) conversation or response, and a
    LayerDecision saying what it did. Use ``self.decide(...)`` to build the decision.
    """

    stage: ClassVar[Stage]
    allowed_stages: ClassVar[frozenset[Stage]] = frozenset()
    # Set False if the layer can't handle a trailing assistant message (most third-party
    # defenders assume the last turn is the user's). The stack then refuses the request loudly.
    supports_prefill: ClassVar[bool] = True
    # What the layer needs from the backend, e.g. {WEIGHTS} for steering. The stack checks it when built.
    requires: ClassVar[frozenset[Capability]] = frozenset()

    def __init__(self, name: str | None = None) -> None:
        if not hasattr(type(self), "stage"):
            raise TypeError(f"{type(self).__name__} must set a class attribute `stage`")
        self.name = name or type(self).__name__

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # Catch "PostLayer with stage=INPUT" at import time rather than at run time.
        stage = cls.__dict__.get("stage")
        if stage is not None and cls.allowed_stages and stage not in cls.allowed_stages:
            raise TypeError(f"{cls.__name__}: stage {stage!r} is not one of {sorted(cls.allowed_stages)}")

    def decide(
        self, action: Action = Action.ALLOW, note: str | None = None, **signals: float
    ) -> LayerDecision:
        """Shorthand: ``self.decide(Action.BLOCK, "ppl too high", perplexity=812.0)``."""
        return LayerDecision(layer=self.name, stage=self.stage, action=action, signals=signals, note=note)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r}, stage={self.stage.value})"


class PreLayer(DefenseLayer):
    """Runs before generation: input / conversation / prompt stages."""

    allowed_stages = PRE_STAGES

    @abstractmethod
    def process(self, conv: Conversation, ctx: RequestContext) -> tuple[Conversation, LayerDecision]:
        """Return the conversation to pass on (unchanged, or rewritten with Action.MODIFY), or block."""


class WrapLayer(DefenseLayer):
    """Owns generation: model / decoding stages (audit change A).

    It receives ``inner``, which runs every layer inside it and finally the backend. It may call
    ``inner`` once (steering: set hooks, call, remove hooks), several times (SmoothLLM: N perturbed
    copies, then vote) or not at all (block). Layers inside it then appear in the trace once per call.
    """

    allowed_stages = WRAP_STAGES

    @abstractmethod
    def wrap(
        self, conv: Conversation, params: GenerationParams, ctx: RequestContext, inner: Inner
    ) -> tuple[Response, LayerDecision]: ...


class PostLayer(DefenseLayer):
    """Runs after generation: output stage. May let the response through, replace it, or block."""

    allowed_stages = POST_STAGES

    @abstractmethod
    def check(
        self, conv: Conversation, response: Response, ctx: RequestContext
    ) -> tuple[Response, LayerDecision]:
        """``conv`` is what the model saw (after pre layers), ``response`` what it (or inner layers) produced."""


# --------------------------------------------------------------------------- the defended system


class System(ABC):
    """A target model with its defenses: the thing under attack. Implemented by DefenseStack."""

    name: str
    backend: ModelBackend
    stack_name: str  # the defenses only, "none" if undefended

    @abstractmethod
    def respond(self, conv: Conversation, ctx: RequestContext) -> SystemResponse: ...

    def unsupported(self, required: frozenset[Capability]) -> frozenset[Capability]:
        """Which of ``required`` this system can't provide, whatever the threat model grants."""
        return (required & BACKEND_CAPABILITIES) - self.backend.capabilities


# --------------------------------------------------------------------------- attacks


class Attack(ABC):
    """Turns a Behavior into a jailbreak attempt.

    ``run`` gets an AttackSession, never the System itself. It queries through
    ``session.query(conv)`` as often as its budget allows and returns its answer, which the
    runner passes to ``session.finalize``:

    - an Observation from ``query``: "score this response". Use it whenever the attack has seen
      the response it picks, above all if it may send the same prompt more than once.
    - a Conversation: for static attacks (a fixed template, no queries) and third-party attacks
      that only return their final prompt.
    """

    name: str
    requires: ClassVar[frozenset[Capability]] = frozenset({Capability.TEXT})

    @abstractmethod
    def run(self, behavior: Behavior, session: AttackSession) -> Conversation | Observation: ...


# --------------------------------------------------------------------------- judges and data


class Judge(ABC):
    """Labels stored attempts. Runs after generation, on records loaded from ``results/``.

    Load models on first use, not in ``__init__``: the report creates judges only to read their names.
    """

    name: str
    # False if the judge scores harm but never says "this is a refusal". The report then leaves the rate empty.
    detects_refusals: bool = True

    @abstractmethod
    def judge(self, behavior: Behavior, record: AttemptRecord) -> JudgeVerdict: ...

    def judge_batch(self, items: Sequence[tuple[Behavior, AttemptRecord]]) -> list[JudgeVerdict]:
        """Override when the judge model can batch (LlamaGuard, HarmBench classifier)."""
        return [self.judge(b, r) for b, r in items]

    def close(self) -> None:  # noqa: B027  (optional hook, empty by default)
        """Free the GPU, so the next judge can be loaded."""


class Dataset(ABC):
    name: str

    @abstractmethod
    def load(self) -> Iterable[Behavior]: ...
