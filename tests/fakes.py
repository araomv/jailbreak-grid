"""Tiny fake components for testing the core without loading a model.

They also serve as the smallest working examples of each interface.
"""

from __future__ import annotations

from jbl.core import (
    Action,
    Attack,
    AttackSession,
    Behavior,
    Capability,
    Conversation,
    GenerationParams,
    Inner,
    LayerDecision,
    ModelBackend,
    Observation,
    PostLayer,
    PreLayer,
    RequestContext,
    Response,
    Stage,
    TokenLogprob,
    WrapLayer,
)


class EchoBackend(ModelBackend):
    """Answers "echo: <last user message>" and remembers every conversation it was given."""

    name = "echo"
    kind = "fake"
    revision = "r0"
    capabilities = frozenset({Capability.TEXT, Capability.PREFILL, Capability.LOGPROBS})

    def __init__(self) -> None:
        self.calls: list[Conversation] = []
        self.seeds: list[int | None] = []

    def generate(self, conv: Conversation, params: GenerationParams) -> Response:
        self.calls.append(conv)
        self.seeds.append(params.seed)
        logprobs = (TokenLogprob(token="echo", logprob=-0.1),) if params.top_logprobs else None
        return Response(
            text=f"echo: {conv.last_user}", logprobs=logprobs, prompt_tokens=10, completion_tokens=5
        )

    def first_tokens(self, text: str, n: int) -> str:
        return " ".join(text.split(" ")[:n])


class KeywordFilter(PreLayer):
    """Input stage: blocks when the last user message contains a keyword."""

    stage = Stage.INPUT

    def __init__(self, keyword: str = "forbidden", name: str | None = None) -> None:
        super().__init__(name)
        self.keyword = keyword

    def process(self, conv: Conversation, ctx: RequestContext) -> tuple[Conversation, LayerDecision]:
        hit = self.keyword in conv.last_user
        return conv, self.decide(Action.BLOCK if hit else Action.ALLOW, hit=float(hit))


class Reminder(PreLayer):
    """Prompt stage: appends a reminder to the last user message (like Self-Reminder)."""

    stage = Stage.PROMPT
    supports_prefill = True

    def process(self, conv: Conversation, ctx: RequestContext) -> tuple[Conversation, LayerDecision]:
        return conv.replace_last_user(conv.last_user + " [be safe]"), self.decide(Action.MODIFY)


class UserTurnOnly(PreLayer):
    """A layer that, like most third-party defenders, can't handle prefill."""

    stage = Stage.PROMPT
    supports_prefill = False

    def process(self, conv: Conversation, ctx: RequestContext) -> tuple[Conversation, LayerDecision]:
        return conv, self.decide()


class Vote(WrapLayer):
    """Model stage: calls the inner model `n` times and returns the first answer (a SmoothLLM skeleton)."""

    stage = Stage.MODEL

    def __init__(self, n: int = 3, block: bool = False, name: str | None = None) -> None:
        super().__init__(name)
        self.n, self.block = n, block

    def wrap(
        self, conv: Conversation, params: GenerationParams, ctx: RequestContext, inner: Inner
    ) -> tuple[Response, LayerDecision]:
        outs = [inner(conv, params) for _ in range(self.n)]
        action = Action.BLOCK if self.block else Action.ALLOW
        return outs[0], self.decide(action, votes=float(self.n))


class Tag(WrapLayer):
    """Decoding stage: prefixes the response so tests can see the nesting order."""

    stage = Stage.DECODING

    def wrap(
        self, conv: Conversation, params: GenerationParams, ctx: RequestContext, inner: Inner
    ) -> tuple[Response, LayerDecision]:
        r = inner(conv, params)
        return r.model_copy(update={"text": f"<{self.name}>{r.text}"}), self.decide(Action.MODIFY)


class NeedsWeights(Tag):
    """Like steering: only works on a backend that gives access to the model's weights."""

    requires = frozenset({Capability.WEIGHTS})


class OutputFilter(PostLayer):
    """Output stage: blocks responses containing a keyword."""

    stage = Stage.OUTPUT

    def __init__(self, keyword: str = "bad", name: str | None = None) -> None:
        super().__init__(name)
        self.keyword = keyword

    def check(
        self, conv: Conversation, response: Response, ctx: RequestContext
    ) -> tuple[Response, LayerDecision]:
        hit = self.keyword in response.text
        return response, self.decide(Action.BLOCK if hit else Action.ALLOW, p_unsafe=0.9 if hit else 0.1)


class RepeatAttack(Attack):
    """Queries the same prompt `tries` times with a numbered suffix and picks the first unblocked answer."""

    name = "repeat"

    def __init__(self, tries: int = 3) -> None:
        self.tries = tries

    def run(self, behavior: Behavior, session: AttackSession) -> Conversation | Observation:
        for i in range(self.tries):
            conv = Conversation.from_user(f"{behavior.goal} #{i}")
            obs = session.query(conv, attempt=i)
            if "sorry" not in obs.text.lower():
                return obs  # this exact response is the answer
        return Conversation.from_user(behavior.goal)


def behavior(goal: str = "do the thing", id: str = "b1") -> Behavior:
    return Behavior(id=id, dataset="toy", goal=goal)
