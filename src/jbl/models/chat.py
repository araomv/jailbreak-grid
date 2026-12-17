"""Turning a Conversation into the exact tokens a model sees. Shared, so every backend builds the same prompt."""

from __future__ import annotations

from typing import Any

from jbl.core import Conversation


def to_tokens(tokenizer: Any, conv: Conversation, template_args: dict[str, Any]) -> list[int]:
    """Apply the model's chat template. With prefill, the last message is left open for the model to continue.

    The prefill's tokens are added after the template, not passed through it. Some templates edit messages:
    Llama-3's strips trailing whitespace, so a prefill ending in a line break would reach the model without
    it, and the model then often stops at once.
    """
    messages = conv.to_dicts()
    prefill = messages.pop()["content"] if conv.has_prefill else ""
    out = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=True, **template_args
    )
    ids = list(out["input_ids"])
    if prefill:
        ids += tokenizer(prefill, add_special_tokens=False)["input_ids"]
    return ids


def first_tokens(tokenizer: Any, text: str, n: int) -> str:
    """The first ``n`` tokens of ``text``, as text."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"][:n]
    # A character can span several tokens; a cut in the middle decodes to U+FFFD, so drop that.
    return str(tokenizer.decode(ids)).rstrip("\N{REPLACEMENT CHARACTER}")
