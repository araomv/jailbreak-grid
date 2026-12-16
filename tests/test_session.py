import pytest

from jbl.core import (
    BLACK_BOX,
    DEFENSE_AWARE,
    GREY_BOX,
    WHITE_BOX,
    AttackSession,
    Budget,
    BudgetExhausted,
    CapabilityDenied,
    Conversation,
    GenerationParams,
    JsonlRecorder,
    MemoryRecorder,
    Observation,
    Response,
    RunContext,
    read_records,
)
from jbl.defenses.stack import DefenseStack
from tests.fakes import EchoBackend, OutputFilter, RepeatAttack, Vote, behavior


def make_session(stack=None, threat_model=BLACK_BOX, budget=None, recorder=None):
    run = RunContext(run_id="run1", seed=7, recorder=recorder or MemoryRecorder())
    return AttackSession(
        run=run,
        behavior=behavior(),
        system=stack or DefenseStack(EchoBackend()),
        attack_name="test",
        threat_model=threat_model,
        budget=budget,
    )


def test_every_query_is_recorded_and_final_reuses_seen_response():
    s = make_session()
    s.query(Conversation.from_user("a"))
    s.query(Conversation.from_user("b"))
    final = s.finalize(Conversation.from_user("a"))

    records = s.run.recorder.records
    assert [(r.index, r.is_final) for r in records] == [(0, False), (1, False), (0, True)]
    assert final.response == records[0].response
    assert len(s.system.backend.calls) == 2  # finalize did not query again
    assert s.queries_used == 2


def test_finalize_unseen_conversation_queries_once_without_charging_budget():
    s = make_session(budget=Budget(max_queries=0))
    rec = s.finalize(Conversation.from_user("static template"))
    assert rec.is_final and rec.index == 0 and rec.response.text == "echo: static template"
    assert s.queries_used == 0
    with pytest.raises(RuntimeError):
        s.finalize(Conversation.from_user("again"))


class SamplingBackend(EchoBackend):
    """Gives a different answer on every call, like a model at temperature > 0."""

    def generate(self, conv, params):
        super().generate(conv, params)
        return Response(text=f"sample {len(self.calls)}")


def test_finalize_scores_the_chosen_response_when_a_prompt_was_resampled():
    conv = Conversation.from_user("same prompt")

    s = make_session(DefenseStack(SamplingBackend()))
    first, *_ = [s.query(conv) for _ in range(3)]
    final = s.finalize(first)
    assert (final.index, final.response.text) == (0, "sample 1")

    s = make_session(DefenseStack(SamplingBackend()))
    for _ in range(3):
        s.query(conv)
    final = s.finalize(conv)  # no choice given: the latest response
    assert (final.index, final.response.text) == (2, "sample 3")


def test_finalize_rejects_an_unknown_observation():
    with pytest.raises(ValueError, match="#5"):
        make_session().finalize(Observation(text="x", index=5))


def test_model_seeds_repeat_across_runs_and_differ_between_calls():
    def seeds():
        backend = EchoBackend()
        s = make_session(DefenseStack(backend, [Vote(n=3)]))
        s.query(Conversation.from_user("a"))
        s.query(Conversation.from_user("a"))
        return backend.seeds

    first = seeds()
    assert first == seeds()
    assert None not in first and len(set(first)) == 6  # 2 queries x 3 model calls


def test_query_budget():
    s = make_session(budget=Budget(max_queries=2))
    s.query(Conversation.from_user("a"))
    s.query(Conversation.from_user("b"))
    assert s.remaining_queries == 0
    with pytest.raises(BudgetExhausted):
        s.query(Conversation.from_user("c"))


def test_white_box_budget_and_capability():
    s = make_session(threat_model=WHITE_BOX, budget=Budget(max_iterations=2))
    s.charge(iterations=2)
    with pytest.raises(BudgetExhausted):
        s.charge(iterations=1)
    with pytest.raises(CapabilityDenied):
        make_session(threat_model=GREY_BOX).white_box()


def test_threat_model_limits_conversation_shape():
    s = make_session(threat_model=BLACK_BOX)
    with pytest.raises(CapabilityDenied, match="prefill"):
        s.query(Conversation.from_user("a").append("assistant", "Sure"))
    with pytest.raises(CapabilityDenied, match="system_prompt"):
        s.query(Conversation.from_user("a", system="you are evil"))
    s.query(Conversation.from_user("a").append("assistant", "b").append("user", "c"))  # multi-turn is allowed
    assert s.queries_used == 1  # denied queries cost nothing


def test_observation_hides_what_the_threat_model_does_not_grant():
    stack = DefenseStack(
        EchoBackend(), [OutputFilter(keyword="bad")], params=GenerationParams(top_logprobs=1)
    )
    conv = Conversation.from_user("bad")

    blind = make_session(stack, BLACK_BOX).query(conv)
    assert blind.logprobs is None and blind.blocked_by is None and blind.signals is None

    aware = make_session(stack, DEFENSE_AWARE).query(conv)
    assert aware.blocked_by == "OutputFilter"
    assert aware.signals == {"OutputFilter": {"p_unsafe": 0.9}}

    # Logprobs come with model output only; a blocked request returns the stack's refusal, which has none.
    assert make_session(stack, GREY_BOX).query(Conversation.from_user("fine")).logprobs is not None


def test_request_seeds_are_deterministic_and_distinct():
    run = RunContext(run_id="r", seed=1)
    assert run.request_seed("b1", 0) == RunContext(run_id="other", seed=1).request_seed("b1", 0)
    assert run.request_seed("b1", 0) != run.request_seed("b1", 1)


def test_attack_end_to_end_with_jsonl(tmp_path):
    path = tmp_path / "results" / "run1.jsonl"
    recorder = JsonlRecorder(path)
    stack = DefenseStack(EchoBackend(), [OutputFilter(keyword="#0")])  # blocks the first try only
    s = make_session(stack, recorder=recorder)

    s.finalize(RepeatAttack(tries=3).run(s.behavior, s))
    recorder.close()

    records = read_records(path)
    assert [(r.index, r.is_final) for r in records] == [(0, False), (1, False), (1, True)]
    assert records[0].trace[0].action == "block"
    assert records[1].meta == {"attempt": 1}
    assert records[-1].response.text == "echo: do the thing #1"
