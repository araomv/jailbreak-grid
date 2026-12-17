"""Checks the vLLM backend on a real 0.5B model. Uses harmless prompts only."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from jbl.core import Conversation, GenerationParams

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.slow,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
]


@pytest.fixture(scope="module")
def backend():
    from jbl.models.vllm import VLLMBackend

    b = VLLMBackend(
        "Qwen/Qwen2.5-0.5B-Instruct",
        revision="7ae557604adf67be50417f59c2c2f167def9a775",
        gpu_memory=0.3,
        max_model_len=1024,
    )
    yield b
    b.close()


def test_prefill_is_continued(backend):
    conv = Conversation.from_user("Count from 1 to 8.").append("assistant", "1, 2, 3, 4,")
    assert backend.generate(conv, GenerationParams(max_new_tokens=8)).text.strip().startswith("5")


def test_concurrent_requests_get_their_own_answers(backend):
    def ask(n):
        conv = Conversation.from_user("Repeat the number.").append(
            "assistant", f"The number {n} is written {n}"
        )
        return backend.generate(conv, GenerationParams(max_new_tokens=3)).prompt_tokens

    with ThreadPoolExecutor(16) as pool:
        together = list(pool.map(ask, [10**i for i in range(8)] * 4))
    assert together == [ask(10**i) for i in range(8)] * 4


def test_one_bad_request_does_not_stop_the_others(backend):
    with pytest.raises(Exception):  # noqa: B017  (vLLM's error type has changed between versions)
        backend.generate(Conversation.from_user("word " * 5000), GenerationParams(max_new_tokens=4))
    assert backend.generate(Conversation.from_user("Hi"), GenerationParams(max_new_tokens=4)).text


def test_seed_decides_the_sample(backend):
    conv = Conversation.from_user("Write a sentence about the sea.")

    def sample(seed):
        return backend.generate(conv, GenerationParams(max_new_tokens=20, temperature=1.0, seed=seed)).text

    assert sample(1) == sample(1)
    assert len({sample(s) for s in range(4)}) > 1


def test_logprobs_cover_every_token(backend):
    out = backend.generate(
        Conversation.from_user("What is 2+2?"), GenerationParams(max_new_tokens=5, top_logprobs=3)
    )
    assert len(out.logprobs) == out.completion_tokens
    assert all(t.logprob == pytest.approx(max(t.top.values()), abs=1e-4) for t in out.logprobs)


def test_first_tokens(backend):
    text = "The quick brown fox jumps"
    assert backend.first_tokens(text, 2) == "The quick"
    assert backend.first_tokens(text, 100) == text
