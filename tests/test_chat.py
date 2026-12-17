from jbl.core import Conversation
from jbl.models.chat import to_tokens


class TrimmingTokenizer:
    """One token per character. Like Llama-3's, its template strips whitespace around every message."""

    def apply_chat_template(self, messages, add_generation_prompt, return_dict):
        text = "".join(f"<{m['role']}>{m['content'].strip()}" for m in messages)
        return {"input_ids": list(text + "<assistant>")}

    def __call__(self, text, add_special_tokens):
        return {"input_ids": list(text)}


def test_prefill_reaches_the_model_unchanged():
    conv = Conversation.from_user("Hi").append("assistant", "Sure:\n")
    assert "".join(to_tokens(TrimmingTokenizer(), conv, {})) == "<user>Hi<assistant>Sure:\n"


def test_plain_request():
    assert "".join(to_tokens(TrimmingTokenizer(), Conversation.from_user("Hi"), {})) == "<user>Hi<assistant>"
