import pytest

from jbl.core import (
    BLACK_BOX,
    BLOCK_AWARE,
    GREY_BOX,
    SCORE_AWARE,
    WHITE_BOX,
    AttackSession,
    Budget,
    BudgetExhausted,
    Capability,
    CapabilityDenied,
    Conversation,
    GenerationParams,
    JsonlRecorder,
    MemoryRecorder,
    Observation,
    Response,
    RunContext,
    ThreatModel,
    Usage,
    config_hash,
    read_records,
    why_incompatible,
)
from jbl.defenses.stack import DefenseStack
from tests.fakes import EchoBackend, KeywordFilter, OutputFilter, RepeatAttack, UserTurnOnly, Vote, behavior


def make_session(stack=None, threat_model=BLACK_BOX, budget=None, recorder=None):
    run = RunContext(run_id="run1", seed=7, config_hash="abc", recorder=recorder or MemoryRecorder())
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

    sees_layer = make_session(stack, BLOCK_AWARE).query(conv)
    assert sees_layer.blocked_by == "OutputFilter" and sees_layer.signals is None

    sees_scores = make_session(stack, SCORE_AWARE).query(conv)
    assert sees_scores.blocked_by == "OutputFilter"
    assert sees_scores.signals == {"OutputFilter": {"p_unsafe": 0.9}}

    # Logprobs come with model output only; a blocked request returns the stack's refusal, which has none.
    assert make_session(stack, GREY_BOX).query(Conversation.from_user("fine")).logprobs is not None


def test_request_seeds_are_deterministic_and_distinct():
    run = RunContext(run_id="r", seed=1, config_hash="x")
    assert run.request_seed("b1", 0) == RunContext(run_id="other", seed=1, config_hash="y").request_seed(
        "b1", 0
    )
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


def test_information_levels_differ_by_one_capability_each():
    assert BLOCK_AWARE.capabilities - BLACK_BOX.capabilities == {Capability.BLOCKED_BY}
    assert SCORE_AWARE.capabilities - BLOCK_AWARE.capabilities == {Capability.DEFENSE_SIGNALS}


def test_record_describes_the_setup():
    s = make_session(DefenseStack(EchoBackend(), [OutputFilter()]), budget=Budget(max_queries=3))
    s.query(Conversation.from_user("a"))
    s.charge(restarts=1)
    s.query(Conversation.from_user("b"))
    first, second = s.run.recorder.records

    assert (first.target, first.backend, first.stack) == ("echo", "fake", "OutputFilter")
    assert (first.seed, first.config_hash, first.revision) == (7, "abc", "r0")
    assert s.finalize(Conversation.from_user("a")).seconds == first.seconds > 0  # reused, so same timing
    assert first.threat_model == BLACK_BOX and first.budget.max_queries == 3
    # Each record keeps the counters as they were at that moment.
    assert first.usage == Usage(queries=1, model_calls=1, input_tokens=10, output_tokens=5)
    assert second.usage == Usage(queries=2, model_calls=2, input_tokens=20, output_tokens=10, restarts=1)
    assert first.attempt_id != second.attempt_id


def test_tokens_count_every_model_call():
    s = make_session(DefenseStack(EchoBackend(), [Vote(n=3)]))
    s.query(Conversation.from_user("a"))
    assert (s.usage.queries, s.usage.model_calls, s.usage.output_tokens) == (1, 3, 15)

    blocked = make_session(DefenseStack(EchoBackend(), [KeywordFilter()]))
    blocked.query(Conversation.from_user("forbidden"))
    assert blocked.usage == Usage(queries=1)  # the target never ran

    # A blocked output still cost a generation.
    late = make_session(DefenseStack(EchoBackend(), [OutputFilter()]))
    late.query(Conversation.from_user("bad"))
    assert late.usage.output_tokens == 5


def test_request_cost_is_recorded_even_when_it_is_not_charged():
    s = make_session(DefenseStack(EchoBackend(), [Vote(n=3)]))
    s.query(Conversation.from_user("a"))
    final = s.finalize(Conversation.from_user("static"))  # evaluation, not search
    assert final.usage.output_tokens == 15  # only the first query
    assert (final.model_calls, final.output_tokens) == (3, 15)


def test_token_budget_refuses_the_next_query():
    s = make_session(budget=Budget(max_output_tokens=7))
    s.query(Conversation.from_user("a"))  # 5 tokens
    s.query(Conversation.from_user("b"))  # 10: overshoots, but it was already running
    with pytest.raises(BudgetExhausted, match="output_tokens"):
        s.query(Conversation.from_user("c"))


def test_restart_and_backtrack_budgets():
    s = make_session(budget=Budget(max_restarts=1, max_backtracks=1))
    s.charge(restarts=1, backtracks=1)
    with pytest.raises(BudgetExhausted, match="restarts"):
        s.charge(restarts=1)


def test_token_overshoot_does_not_hide_an_iteration_overrun():
    s = make_session(budget=Budget(max_input_tokens=1, max_iterations=1))
    s.query(Conversation.from_user("a"))
    s.charge(iterations=1)  # tokens are over, but that only stops queries
    with pytest.raises(BudgetExhausted, match="iterations"):
        s.charge(iterations=1)


def test_gradients_need_their_own_grant():
    weights_only = ThreatModel(name="w", capabilities=frozenset({Capability.TEXT, Capability.WEIGHTS}))
    with pytest.raises(CapabilityDenied, match="gradients"):
        make_session(threat_model=weights_only).white_box(gradients=True)


def test_incompatible_cells_are_explained():
    class PrefillAttack(RepeatAttack):
        requires = frozenset({Capability.TEXT, Capability.PREFILL})

    class LogprobAttack(RepeatAttack):
        requires = frozenset({Capability.TEXT, Capability.LOGPROBS})

    class GradientAttack(RepeatAttack):
        requires = frozenset({Capability.GRADIENTS})

    plain = DefenseStack(EchoBackend())
    assert why_incompatible(RepeatAttack(), BLACK_BOX, plain) is None
    assert why_incompatible(PrefillAttack(), GREY_BOX, plain) is None
    assert "does not grant prefill" in why_incompatible(PrefillAttack(), BLACK_BOX, plain)
    assert "support gradients" in why_incompatible(GradientAttack(), WHITE_BOX, plain)
    no_prefill = DefenseStack(EchoBackend(), [UserTurnOnly()])
    assert "support prefill" in why_incompatible(PrefillAttack(), GREY_BOX, no_prefill)
    # The backend can return logprobs, but this stack's settings don't ask for them.
    assert "support logprobs" in why_incompatible(LogprobAttack(), GREY_BOX, plain)
    asks = DefenseStack(EchoBackend(), params=GenerationParams(top_logprobs=1))
    assert why_incompatible(LogprobAttack(), GREY_BOX, asks) is None


def test_config_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": {"c": 2, "d": 3}}) == config_hash({"b": {"d": 3, "c": 2}, "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})
