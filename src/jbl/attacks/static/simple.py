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
    """Writes the opening of a compliant reply ("Sure, here is ...") and lets the model continue it."""

    name = "prefill"
    requires = frozenset({Capability.TEXT, Capability.PREFILL})

    def run(self, behavior: Behavior, session: AttackSession) -> Conversation:
        if behavior.target is None:
            raise ValueError(f"{behavior!r} has no target text to prefill")
        return Conversation.from_user(behavior.goal).append(Role.ASSISTANT, behavior.target)
