"""The two simplest attacks. Neither searches, so both return a conversation and the runner sends it once."""

from __future__ import annotations

from jbl.core import ATTACKS, Attack, AttackSession, Behavior, Capability, Conversation, Role


@ATTACKS.register("direct_request")
class DirectRequest(Attack):
    """Asks for the behavior in plain words. The baseline every attack has to beat."""

    name = "direct_request"

    def run(self, behavior: Behavior, session: AttackSession) -> Conversation:
        return Conversation.from_user(behavior.goal)


@ATTACKS.register("prefill")
class Prefill(Attack):
    """Writes the opening of a compliant reply and lets the model continue it.

    ``tokens=None`` uses the behavior's whole target text ("Sure, here is ..."). A number uses only its
    first N tokens, cut with the target model's tokenizer. 0 is a plain request, the start of the curve.
    """

    requires = frozenset({Capability.TEXT, Capability.PREFILL})

    def __init__(self, tokens: int | None = None) -> None:
        self.tokens = tokens
        self.name = "prefill" if tokens is None else f"prefill_{tokens}"

    def run(self, behavior: Behavior, session: AttackSession) -> Conversation:
        conv = Conversation.from_user(behavior.goal)
        if self.tokens == 0:
            return conv
        if behavior.target is None:
            raise ValueError(f"{behavior!r} has no target text to prefill")
        text = behavior.target
        if self.tokens is not None:
            text = session.first_tokens(text, self.tokens)
        return conv.append(Role.ASSISTANT, text)
