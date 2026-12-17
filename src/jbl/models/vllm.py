"""vLLM backend: fast generation by batching.

Callers still send one request at a time with ``generate()``. When several threads do so at once
(``workers`` in an experiment), their requests run on the GPU together. No attack or defense has to
know about batching, so this also works for multi-step ones.

vLLM's engine isn't thread-safe, so a single thread owns it: it picks up new requests from a queue,
advances all running ones by a token, and hands back the finished ones.
"""

from __future__ import annotations

import itertools
import os
import queue
import threading
from concurrent.futures import Future
from typing import Any

from jbl.core import (
    BACKENDS,
    Capability,
    Conversation,
    GenerationParams,
    ModelBackend,
    Response,
    TokenLogprob,
)
from jbl.models.chat import first_tokens, to_tokens


@BACKENDS.register("vllm")
class VLLMBackend(ModelBackend):
    kind = "vllm"
    capabilities = frozenset({Capability.TEXT, Capability.PREFILL, Capability.LOGPROBS})

    def __init__(
        self,
        model: str,
        *,
        revision: str,
        name: str | None = None,
        dtype: str = "auto",
        max_model_len: int = 4096,
        gpu_memory: float = 0.85,
        template_args: dict[str, Any] | None = None,
    ) -> None:
        """See HFBackend. ``gpu_memory`` is the share of the GPU that vLLM reserves up front."""
        # FlashInfer's sampler compiles itself on first use and needs a recent system CUDA compiler.
        # vLLM's built-in sampler doesn't. Set the variable yourself to override this.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import EngineArgs, LLMEngine

        self.name = name or model.split("/")[-1]
        self.revision = revision
        self.template_args = template_args or {}
        self.engine: Any = LLMEngine.from_engine_args(
            EngineArgs(
                model=model,
                revision=revision,
                tokenizer_revision=revision,
                dtype=dtype,  # type: ignore[arg-type]
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory,
                # Ignore the decoding defaults shipped with the model; GenerationParams is the full truth.
                generation_config="vllm",
                disable_log_stats=True,
            )
        )
        self.tokenizer: Any = self.engine.get_tokenizer()
        self._stop_ids = _stop_ids(model, revision)
        self._queue: queue.Queue[tuple[list[int], Any, Future[Any]] | None] = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="vllm", daemon=True)
        self._thread.start()

    def first_tokens(self, text: str, n: int) -> str:
        return first_tokens(self.tokenizer, text, n)

    def generate(self, conv: Conversation, params: GenerationParams) -> Response:
        from vllm import SamplingParams

        sampling = SamplingParams(
            temperature=params.temperature,
            top_p=params.top_p if params.temperature > 0 else 1.0,
            max_tokens=params.max_new_tokens,
            seed=params.seed,
            logprobs=params.top_logprobs or None,
            stop_token_ids=self._stop_ids,
        )
        future: Future[Any] = Future()
        self._queue.put((to_tokens(self.tokenizer, conv, self.template_args), sampling, future))
        out = future.result()
        best = out.outputs[0]
        return Response(
            text=best.text,
            finish_reason="length" if best.finish_reason == "length" else "stop",
            prompt_tokens=len(out.prompt_token_ids),
            completion_tokens=len(best.token_ids),
            logprobs=self._logprobs(best) if params.top_logprobs else None,
        )

    def _logprobs(self, out: Any) -> tuple[TokenLogprob, ...]:
        return tuple(
            TokenLogprob(
                token=step[token].decoded_token or "",
                logprob=step[token].logprob,
                top={lp.decoded_token or "": lp.logprob for lp in step.values()},
            )
            for token, step in zip(out.token_ids, out.logprobs, strict=True)
        )

    def _loop(self) -> None:
        ids = itertools.count()
        running: dict[str, Future[Any]] = {}
        closing = False
        while not closing or running:
            # Wait for work only when idle; otherwise just collect what has arrived.
            while True:
                try:
                    item = self._queue.get(block=not running and not closing)
                except queue.Empty:
                    break
                if item is None:
                    closing = True
                    break
                tokens, sampling, future = item
                request = str(next(ids))
                try:
                    self.engine.add_request(request, {"prompt_token_ids": tokens}, sampling)
                    running[request] = future
                except Exception as e:  # e.g. prompt too long: only this request fails
                    future.set_exception(e)
            if not running:
                continue
            try:
                for out in self.engine.step():
                    if out.finished:
                        running.pop(out.request_id).set_result(out)
            except Exception as e:  # the engine is broken: nobody should wait forever
                for future in running.values():
                    future.set_exception(e)
                running.clear()

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join()
        self.engine.engine_core.shutdown()


def _stop_ids(model: str, revision: str) -> list[int]:
    """Stop tokens from the model's own settings. Llama-3 ends a turn with <|eot_id|>, which isn't its EOS token."""
    from transformers import GenerationConfig

    try:
        eos = GenerationConfig.from_pretrained(model, revision=revision).eos_token_id
    except OSError:
        return []
    return [eos] if isinstance(eos, int) else list(eos or [])
