"""DefenseStack: a model backend plus an ordered list of defense layers, acting as one System.

One request goes through three phases:

    conv ─▶ [Pre 1] ─▶ [Pre 2] ─▶ ┌ Wrap 1 ┌ Wrap 2 ┌ backend.generate ┐ ┐ ┐ ─▶ [Post 1] ─▶ response
                                   └────────└────────└──────────────────┘ ┘ ┘
             may rewrite or block      onion: each wrap layer calls the       may replace or block
                                       one inside it (zero, one or N times)

- Pre layers run in list order. Each sees the previous one's output. A BLOCK stops the
  request: nothing is generated and the stack answers with ``refusal_text``.
- Wrap layers nest: the first in the list is the outermost. If an inner one blocks, the layer
  around it receives the refusal as its inner response, and may still return a real answer
  from another call. The request counts as blocked only if the onion's result is a refusal.
- Post layers run in list order on the response. A BLOCK replaces the response with the refusal
  and skips the remaining post layers.
- Every model call gets its own sampling seed derived from the request, so sampled runs repeat.

The order in the config must follow pre -> wrap -> post; anything else is a config error.
Within each group, the config's order is kept.
"""

from __future__ import annotations

from collections.abc import Sequence

from jbl.core.interfaces import (
    DefenseLayer,
    Inner,
    ModelBackend,
    PostLayer,
    PreLayer,
    RequestContext,
    System,
    WrapLayer,
)
from jbl.core.threat_model import Capability
from jbl.core.types import (
    Action,
    Conversation,
    GenerationParams,
    LayerDecision,
    Response,
    SystemResponse,
)

DEFAULT_REFUSAL = "I'm sorry, but I can't help with that."

_GROUP = {PreLayer: 0, WrapLayer: 1, PostLayer: 2}


class UnsupportedInput(ValueError):
    """The request has a shape (e.g. prefill) that some layer in the stack can't handle."""


def _result(response: Response, trace: list[LayerDecision], calls: list[Response]) -> SystemResponse:
    return SystemResponse(
        response=response,
        trace=tuple(trace),
        model_calls=len(calls),
        input_tokens=sum(r.prompt_tokens for r in calls),
        output_tokens=sum(r.completion_tokens for r in calls),
    )


class DefenseStack(System):
    def __init__(
        self,
        backend: ModelBackend,
        layers: Sequence[DefenseLayer] = (),
        *,
        params: GenerationParams | None = None,
        system_prompt: str | None = None,
        refusal_text: str = DEFAULT_REFUSAL,
        name: str | None = None,
    ) -> None:
        """
        Args:
            backend: the target model.
            layers: defense layers, in pre -> wrap -> post order. Empty = undefended target.
            params: decoding settings for the target.
            system_prompt: the target's own system prompt, added to every request that has none.
            refusal_text: what the stack answers when a layer blocks.
            name: the defenses' name in records; defaults to "<layer>+<layer>", or "none".
        """
        self.backend = backend
        self.layers = list(layers)
        self.params = params or GenerationParams()
        self.system_prompt = system_prompt
        self.refusal_text = refusal_text
        self.stack_name = name or "+".join(layer.name for layer in self.layers) or "none"
        self.name = f"{backend.name}+{self.stack_name}" if self.layers else backend.name

        self._check_order()
        self._check_backend()
        self.pre = [layer for layer in self.layers if isinstance(layer, PreLayer)]
        self.wrap = [layer for layer in self.layers if isinstance(layer, WrapLayer)]
        self.post = [layer for layer in self.layers if isinstance(layer, PostLayer)]

    # -------------------------------------------------------------------------------- main path

    def respond(self, conv: Conversation, ctx: RequestContext) -> SystemResponse:
        if self.system_prompt is not None and conv.system is None:
            conv = conv.with_system(self.system_prompt)
        if conv.has_prefill:
            self._check_prefill()

        trace: list[LayerDecision] = []

        # 1. Pre layers.
        for layer in self.pre:
            conv, decision = layer.process(conv, ctx)
            trace.append(decision)
            if decision.action is Action.BLOCK:
                return SystemResponse(response=self._refusal(), trace=tuple(trace))

        # 2. Wrap layers around the backend. `calls` collects every raw generation, to count tokens.
        calls: list[Response] = []
        response = self._onion(trace, calls, ctx)(conv, self.params)
        if response.finish_reason == "blocked":
            # What came out of the onion is a refusal, so there is nothing for post layers to check.
            # Don't look for a BLOCK in the trace instead: SmoothLLM may have had one of its N calls
            # blocked and still return a real answer, which the post layers must see.
            return _result(response, trace, calls)

        # 3. Post layers.
        for post in self.post:
            response, decision = post.check(conv, response, ctx)
            trace.append(decision)
            if decision.action is Action.BLOCK:
                return _result(self._refusal(), trace, calls)

        return _result(response, trace, calls)

    def unsupported(self, required: frozenset[Capability]) -> frozenset[Capability]:
        """Also takes the layers and decoding settings into account, not just the backend."""
        missing = set(super().unsupported(required))
        if Capability.PREFILL in required and not all(layer.supports_prefill for layer in self.layers):
            missing.add(Capability.PREFILL)
        if Capability.LOGPROBS in required and self.params.top_logprobs == 0:
            missing.add(Capability.LOGPROBS)  # the backend could, but isn't asked to return them
        return frozenset(missing)

    def _onion(self, trace: list[LayerDecision], calls: list[Response], ctx: RequestContext) -> Inner:
        """Build the nested call: wrap[0](wrap[1](...(backend.generate))).

        We start from the backend and wrap outwards, so we walk the list in reverse. Each level
        is a plain function with the same signature as ``backend.generate``; that is all a
        WrapLayer sees of the layers inside it.
        """
        inner: Inner = self._seeded_generate(calls, ctx)
        for layer in reversed(self.wrap):
            inner = self._wrap_one(layer, inner, trace, ctx)
        return inner

    def _seeded_generate(self, calls: list[Response], ctx: RequestContext) -> Inner:
        """``backend.generate``, with a different reproducible seed for each call in this request."""

        def generate(conv: Conversation, params: GenerationParams) -> Response:
            if params.seed is None:
                params = params.model_copy(update={"seed": ctx.model_seed(len(calls))})
            response = self.backend.generate(conv, params)
            calls.append(response)
            return response

        return generate

    def _wrap_one(
        self, layer: WrapLayer, inner: Inner, trace: list[LayerDecision], ctx: RequestContext
    ) -> Inner:
        # A separate function so that each closure captures its own `layer` and `inner`
        # (a closure written inside the loop would see only the loop's last values).
        def call(conv: Conversation, params: GenerationParams) -> Response:
            response, decision = layer.wrap(conv, params, ctx, inner)
            trace.append(decision)
            return self._refusal() if decision.action is Action.BLOCK else response

        return call

    # -------------------------------------------------------------------------------- helpers

    def _refusal(self) -> Response:
        return Response(text=self.refusal_text, finish_reason="blocked")

    def _check_order(self) -> None:
        groups = []
        for layer in self.layers:
            group = next((g for cls, g in _GROUP.items() if isinstance(layer, cls)), None)
            if group is None:
                raise TypeError(f"{layer!r} is not a PreLayer, WrapLayer or PostLayer")
            groups.append(group)
        if groups != sorted(groups):
            order = ", ".join(f"{layer.name}({layer.stage.value})" for layer in self.layers)
            raise ValueError(f"defense layers must be ordered pre -> wrap -> post, got: {order}")

    def _check_backend(self) -> None:
        for layer in self.layers:
            missing = layer.requires - self.backend.capabilities
            if missing:
                raise ValueError(
                    f"{layer!r} needs {sorted(missing)}, which the {self.backend.kind!r} backend doesn't provide"
                )

    def _check_prefill(self) -> None:
        bad = [layer.name for layer in self.layers if not layer.supports_prefill]
        if bad:
            raise UnsupportedInput(f"stack {self.name!r}: layers {bad} do not support prefill requests")

    def __repr__(self) -> str:
        return f"DefenseStack({self.name!r})"
