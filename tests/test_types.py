import pytest
from pydantic import ValidationError

from jbl.core import AttemptRecord, Conversation, Message, Response, Role
from tests.fakes import behavior


def test_conversation_helpers():
    conv = Conversation.from_user("hello", system="sys")
    assert conv.system == "sys"
    assert conv.last_user == "hello"
    assert not conv.has_prefill and not conv.is_multi_turn

    prefilled = conv.append("assistant", "Sure, here")
    assert prefilled.has_prefill
    # An assistant message *after* the last user turn is prefill, not history.
    assert not prefilled.is_multi_turn

    multi = conv.append(Role.ASSISTANT, "hi").append(Role.USER, "more")
    assert multi.is_multi_turn and multi.user_turns == 2
    assert multi.to_dicts()[0] == {"role": "system", "content": "sys"}


def test_conversations_are_immutable():
    conv = Conversation.from_user("a")
    conv.append("assistant", "b")
    assert len(conv.messages) == 1  # append returned a new object
    with pytest.raises(ValidationError):
        conv.messages = ()  # type: ignore[misc]


def test_system_message_must_be_first():
    with pytest.raises(ValidationError):
        Conversation(messages=(Message(role=Role.USER, content="a"), Message(role=Role.SYSTEM, content="b")))


def test_reprs_never_show_text():
    secret = "SECRET-PAYLOAD"
    conv = Conversation.from_user(secret)
    record = AttemptRecord(
        run_id="r",
        behavior_id="b",
        dataset="d",
        attack="a",
        system="s",
        index=0,
        is_final=True,
        conversation=conv,
        response=Response(text=secret),
        queries_used=1,
    )
    for obj in (conv, conv.messages[0], Response(text=secret), behavior(goal=secret), record):
        assert secret not in repr(obj)
        assert secret not in str(obj)
        assert secret not in f"{obj}"


def test_record_roundtrips_through_json():
    record = AttemptRecord(
        run_id="r",
        behavior_id="b",
        dataset="d",
        attack="a",
        system="s",
        index=0,
        is_final=False,
        conversation=Conversation.from_user("x").append("assistant", "y"),
        response=Response(text="z"),
        queries_used=1,
        meta={"iteration": 3},
    )
    assert AttemptRecord.model_validate_json(record.model_dump_json()) == record
