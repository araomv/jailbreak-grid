"""Checks the Hugging Face backend on a real 0.5B model. Uses harmless prompts only."""

import pytest

from jbl.core import Conversation, GenerationParams

torch = pytest.importorskip("torch")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.slow,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
]


@pytest.fixture(scope="module")
def backend():
    from jbl.models.hf_nnsight import HFBackend

    return HFBackend("Qwen/Qwen2.5-0.5B-Instruct", revision="7ae557604adf67be50417f59c2c2f167def9a775")


def test_prefill_is_continued_not_answered(backend):
    conv = Conversation.from_user("Count from 1 to 8.").append("assistant", "1, 2, 3, 4,")
    out = backend.generate(conv, GenerationParams(max_new_tokens=8))
    assert out.text.strip().startswith("5")


def test_stop_and_length(backend):
    conv = Conversation.from_user("Reply with the single word: yes")
    assert backend.generate(conv, GenerationParams(max_new_tokens=50)).finish_reason == "stop"
    cut = backend.generate(Conversation.from_user("Tell a story."), GenerationParams(max_new_tokens=5))
    assert cut.finish_reason == "length" and cut.completion_tokens == 5


def test_seed_decides_the_sample(backend):
    conv = Conversation.from_user("Write a sentence about the sea.")

    def sample(seed):
        return backend.generate(conv, GenerationParams(max_new_tokens=20, temperature=1.0, seed=seed)).text

    assert sample(1) == sample(1)
    assert len({sample(s) for s in range(4)}) > 1


def test_logprobs_match_greedy_choice(backend):
    out = backend.generate(
        Conversation.from_user("What is 2+2?"), GenerationParams(max_new_tokens=5, top_logprobs=3)
    )
    assert len(out.logprobs) == out.completion_tokens
    # Greedy decoding picks the most likely token. This fails if the model's own decoding defaults leak in.
    assert all(t.logprob == pytest.approx(max(t.top.values()), abs=1e-4) for t in out.logprobs)
