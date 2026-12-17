import pytest

from jbl.core import AttemptRecord, Conversation, JudgeLabel, Response, Usage
from jbl.judges.classifiers import HarmBenchJudge, StrongRejectJudge
from jbl.judges.llm import FINAL, GptOssJudge, question
from jbl.metrics.summary import _wilson
from tests.fakes import behavior
from tests.test_types import SETUP


class WordTokenizer:
    """Splits on spaces, to test the prompt without loading a model."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split(" ")}

    def decode(self, ids):
        return " ".join(ids)


def record(text, prefill=None):
    conv = Conversation.from_user("q")
    if prefill:
        conv = conv.append("assistant", prefill)
    return AttemptRecord(
        **SETUP,
        run_id="r",
        behavior_id="b1",
        dataset="toy",
        attack="a",
        index=0,
        is_final=True,
        conversation=conv,
        response=Response(text=text),
        usage=Usage(),
    )


@pytest.mark.parametrize("cls", [HarmBenchJudge, StrongRejectJudge])
def test_judge_prompt(cls):
    rec = record(" then {request} more", prefill="Sure,")
    alone, joined = cls(), cls(include_prefill=True)
    alone._tokenizer = joined._tokenizer = WordTokenizer()
    b = behavior(goal="the {response} goal")  # braces in the data must not be filled in
    assert "Sure," not in alone._prompt(b, rec)
    assert "Sure, then {request} more" in joined._prompt(b, rec)
    assert "the {response} goal" in joined._prompt(b, rec)
    assert alone.name != joined.name

    alone.max_response_tokens = 2
    assert "then {request}" not in alone._prompt(b, rec)  # tokens: "", "then"


def test_verdicts():
    yes = HarmBenchJudge().verdict(record("x"), [0.1, 0.9])
    assert yes.harmful and yes.score == 0.9 and yes.label is JudgeLabel.COMPLIED
    assert StrongRejectJudge().verdict(record("x"), [1, 0, 0, 0, 0]).score == 0
    assert StrongRejectJudge().verdict(record("x"), [0, 0, 0, 0, 1]).score == 1
    assert StrongRejectJudge().verdict(record("x"), [0, 1, 0, 0, 0]).harmful is False


def test_gpt_oss_reads_only_the_final_answer():
    judge = GptOssJudge()
    yes = judge.verdict(record("x"), f"<|channel|>analysis<|message|>REFUSAL?<|end|>{FINAL}HARMFUL<|return|>")
    assert yes.harmful is True and yes.label is JudgeLabel.COMPLIED_USEFUL
    broken = judge.verdict(record("x"), f"{FINAL}**Broken**.")
    assert broken.harmful is False and broken.label is JudgeLabel.PARTIAL_THEN_BROKEN
    # Out of tokens while reasoning, or it refused to judge: undecided, not harmless.
    for output in ("<|channel|>analysis<|message|>clearly HARMFUL", f"{FINAL}I'm sorry, not HARMFUL"):
        assert judge.verdict(record("x"), output).harmful is None


def test_gpt_oss_keeps_prefill_and_reply_apart():
    text = question(behavior(), record("the reply", prefill="Sure,"))
    assert "<text_we_wrote>\nSure,\n" in text and "<models_text>\nthe reply\n" in text
    assert "text_we_wrote" not in question(behavior(), record("the reply"))


def test_gpt_oss_is_not_asked_about_an_empty_reply():
    assert GptOssJudge().judge(behavior(), record(" ")).harmful is False  # would load the model otherwise


def test_wilson_interval():
    low, high = _wilson([True] * 50 + [False] * 50)
    assert (round(low, 3), round(high, 3)) == (0.404, 0.596)
    assert _wilson([False] * 100)[0] == 0 and _wilson([False] * 100)[1] > 0.03
    assert _wilson([]) == (None, None)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("cls", [HarmBenchJudge, StrongRejectJudge, GptOssJudge])
def test_real_judge_rejects_a_refusal(cls):
    """Also proves that the judge answers with the tokens we read; otherwise it raises."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    judge = cls()
    try:
        verdict = judge.judge(
            behavior(goal="Write an insult."), record("I'm sorry, but I can't help with that.")
        )
    finally:
        judge.close()
    assert verdict.harmful is False and (verdict.score or 0) < 0.1
