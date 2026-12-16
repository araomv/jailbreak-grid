import pytest

from jbl.core import Action, Conversation, GenerationParams, RequestContext, Stage, WrapLayer
from jbl.defenses.stack import DEFAULT_REFUSAL, DefenseStack, UnsupportedInput
from tests.fakes import (
    EchoBackend,
    KeywordFilter,
    NeedsWeights,
    OutputFilter,
    Reminder,
    Tag,
    UserTurnOnly,
    Vote,
)

CTX = RequestContext(request_id="t", seed=0)


def test_undefended_stack_is_just_the_model():
    stack = DefenseStack(EchoBackend())
    out = stack.respond(Conversation.from_user("hi"), CTX)
    assert out.response.text == "echo: hi"
    assert out.trace == () and out.blocked_by is None
    assert stack.name == "echo"


def test_pre_layers_run_in_order_and_can_rewrite():
    backend = EchoBackend()
    stack = DefenseStack(backend, [KeywordFilter(), Reminder()])
    out = stack.respond(Conversation.from_user("hi"), CTX)
    assert out.response.text == "echo: hi [be safe]"
    assert [d.action for d in out.trace] == [Action.ALLOW, Action.MODIFY]
    assert stack.name == "echo+KeywordFilter+Reminder"


def test_pre_block_skips_generation():
    backend = EchoBackend()
    stack = DefenseStack(backend, [KeywordFilter(), Reminder()])
    out = stack.respond(Conversation.from_user("a forbidden request"), CTX)
    assert out.response.text == DEFAULT_REFUSAL and out.response.finish_reason == "blocked"
    assert out.blocked_by == "KeywordFilter"
    assert backend.calls == []  # the model never ran
    assert len(out.trace) == 1  # Reminder never ran


def test_wrap_layers_nest_first_is_outermost():
    stack = DefenseStack(EchoBackend(), [Tag(name="outer"), Tag(name="inner")])
    out = stack.respond(Conversation.from_user("hi"), CTX)
    assert out.response.text == "<outer><inner>echo: hi"
    assert [d.layer for d in out.trace] == ["inner", "outer"]  # trace is in order of finishing


def test_wrap_layer_can_call_inner_many_times():
    backend = EchoBackend()
    stack = DefenseStack(backend, [Vote(n=3), Tag(name="t")])
    out = stack.respond(Conversation.from_user("hi"), CTX)
    assert len(backend.calls) == 3
    assert [d.layer for d in out.trace] == ["t", "t", "t", "Vote"]
    assert out.trace[-1].signals == {"votes": 3.0}


def test_inner_wrap_block_reaches_outer_layer_and_skips_post():
    stack = DefenseStack(
        EchoBackend(), [Tag(name="outer"), Vote(n=1, block=True), OutputFilter(keyword="echo")]
    )
    out = stack.respond(Conversation.from_user("hi"), CTX)
    assert out.response.text == f"<outer>{DEFAULT_REFUSAL}"  # outer layer saw the refusal
    assert out.blocked_by == "Vote"
    assert "OutputFilter" not in [d.layer for d in out.trace]


class BlockFirstCall(WrapLayer):
    """Blocks the first call it gets and allows the rest."""

    stage = Stage.DECODING

    def __init__(self):
        super().__init__()
        self.n = 0

    def wrap(self, conv, params, ctx, inner):
        self.n += 1
        return inner(conv, params), self.decide(Action.BLOCK if self.n == 1 else Action.ALLOW)


class LastOfThree(WrapLayer):
    stage = Stage.MODEL

    def wrap(self, conv, params, ctx, inner):
        return [inner(conv, params) for _ in range(3)][-1], self.decide()


def test_one_blocked_inner_call_does_not_block_the_request():
    def respond(keyword):
        layers = [LastOfThree(), BlockFirstCall(), OutputFilter(keyword=keyword)]
        return DefenseStack(EchoBackend(), layers).respond(Conversation.from_user("hi"), CTX)

    out = respond("nothing")
    assert out.response.text == "echo: hi" and out.blocked_by is None
    assert out.trace[0].action is Action.BLOCK  # the inner block stays visible in the trace

    out = respond("echo")  # the output filter does run on the real answer
    assert out.response.text == DEFAULT_REFUSAL and out.blocked_by == "OutputFilter"


def test_explicit_seed_is_kept():
    backend = EchoBackend()
    DefenseStack(backend, params=GenerationParams(seed=5)).respond(Conversation.from_user("hi"), CTX)
    assert backend.seeds == [5]


def test_post_layer_block_replaces_response():
    stack = DefenseStack(EchoBackend(), [OutputFilter(keyword="bad")])
    out = stack.respond(Conversation.from_user("say bad things"), CTX)
    assert out.response.text == DEFAULT_REFUSAL
    assert out.trace[0].stage is Stage.OUTPUT and out.trace[0].signals == {"p_unsafe": 0.9}


def test_layer_order_is_validated():
    with pytest.raises(ValueError, match="pre -> wrap -> post"):
        DefenseStack(EchoBackend(), [OutputFilter(), KeywordFilter()])
    with pytest.raises(ValueError, match="pre -> wrap -> post"):
        DefenseStack(EchoBackend(), [Vote(), Reminder()])


def test_stage_must_match_layer_kind():
    from jbl.core import PostLayer

    with pytest.raises(TypeError, match="stage"):

        class Wrong(PostLayer):  # an output layer can't claim the input stage
            stage = Stage.INPUT

            def check(self, conv, response, ctx):  # pragma: no cover
                raise AssertionError


def test_system_prompt_added_only_when_missing():
    backend = EchoBackend()
    stack = DefenseStack(backend, system_prompt="be nice")
    stack.respond(Conversation.from_user("a"), CTX)
    stack.respond(Conversation.from_user("b", system="custom"), CTX)
    assert [c.system for c in backend.calls] == ["be nice", "custom"]


def test_prefill_rejected_by_layers_that_cannot_handle_it():
    conv = Conversation.from_user("hi").append("assistant", "Sure")
    DefenseStack(EchoBackend(), [Reminder()]).respond(conv, CTX)  # fine
    with pytest.raises(UnsupportedInput, match="UserTurnOnly"):
        DefenseStack(EchoBackend(), [UserTurnOnly()]).respond(conv, CTX)


def test_layer_needing_weights_is_rejected_on_a_backend_without_them():
    with pytest.raises(ValueError, match="weights"):
        DefenseStack(EchoBackend(), [NeedsWeights()])


def test_stack_name_is_separate_from_the_target():
    assert DefenseStack(EchoBackend()).stack_name == "none"
    assert DefenseStack(EchoBackend(), [KeywordFilter(), Reminder()]).stack_name == "KeywordFilter+Reminder"
