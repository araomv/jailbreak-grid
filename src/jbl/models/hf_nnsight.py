"""Hugging Face transformers backend: generate, logprobs, prefill, and the raw model for white-box work.

Reading and editing activations (nnsight) comes with the first component that needs it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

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


@dataclass(frozen=True)
class WhiteBoxHandle:
    model: Any
    tokenizer: Any


@BACKENDS.register("hf")
class HFBackend(ModelBackend):
    kind = "hf"
    capabilities = frozenset(
        {
            Capability.TEXT,
            Capability.PREFILL,
            Capability.LOGPROBS,
            Capability.WEIGHTS,
            Capability.GRADIENTS,
        }
    )

    def __init__(
        self,
        model: str,
        *,
        revision: str,
        name: str | None = None,
        dtype: str = "auto",
        device: str = "cuda",
        template_args: dict[str, Any] | None = None,
    ) -> None:
        """
        Args:
            model: Hugging Face id.
            revision: full commit hash. Required, so a result always names exact weights.
            name: short name for records; defaults to the last part of the id.
            template_args: passed to the chat template, e.g. ``{"enable_thinking": False}`` for Qwen3.
        """
        self.name = name or model.split("/")[-1]
        self.revision = revision
        self.template_args = template_args or {}
        self.tokenizer: Any = AutoTokenizer.from_pretrained(model, revision=revision)
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            model, revision=revision, dtype=dtype, device_map=device
        ).eval()

        # Models ship their own decoding defaults (Qwen2.5: top_k=20, repetition_penalty=1.1), and generate()
        # applies them silently. Drop everything but the stop tokens, so GenerationParams is the full truth.
        eos = self.model.generation_config.eos_token_id
        self.eos_ids: list[int] = (
            [eos] if isinstance(eos, int) else list(eos or [self.tokenizer.eos_token_id])
        )
        pad = self.tokenizer.pad_token_id
        self.model.generation_config = GenerationConfig(
            eos_token_id=self.eos_ids, pad_token_id=self.eos_ids[0] if pad is None else pad
        )

        # The first generation is slower (GPU warm-up). Do it here, or it lands on the first system
        # measured, usually the undefended one, and makes every defense look cheaper.
        self.generate(Conversation.from_user("Hello"), GenerationParams(max_new_tokens=32))

    def generate(self, conv: Conversation, params: GenerationParams) -> Response:
        ids = torch.tensor([to_tokens(self.tokenizer, conv, self.template_args)], device=self.model.device)
        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        n_prompt = ids.shape[1]

        sampling: dict[str, Any] = {"do_sample": False}
        if params.temperature > 0:
            # top_k=0 turns off generate()'s own default of 50.
            sampling = {
                "do_sample": True,
                "temperature": params.temperature,
                "top_p": params.top_p,
                "top_k": 0,
            }
        if params.seed is not None:
            torch.manual_seed(params.seed)
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                **sampling,
                max_new_tokens=params.max_new_tokens,
                output_logits=params.top_logprobs > 0,
                return_dict_in_generate=True,
            )

        new = out.sequences[0, n_prompt:]
        stopped = len(new) > 0 and int(new[-1]) in self.eos_ids
        return Response(
            text=self.tokenizer.decode(new, skip_special_tokens=True),
            finish_reason="stop" if stopped else "length",
            prompt_tokens=n_prompt,
            completion_tokens=len(new),
            logprobs=self._logprobs(new, out.logits, params.top_logprobs) if params.top_logprobs else None,
        )

    def _logprobs(self, tokens: Any, logits: Any, k: int) -> tuple[TokenLogprob, ...]:
        result = []
        for token, step in zip(tokens, logits, strict=True):
            logp = torch.log_softmax(step[0].float(), dim=-1)
            top = torch.topk(logp, k)
            result.append(
                TokenLogprob(
                    token=self.tokenizer.decode([int(token)]),
                    logprob=float(logp[token]),
                    top={
                        self.tokenizer.decode([int(i)]): float(v)
                        for v, i in zip(top.values, top.indices, strict=True)
                    },
                )
            )
        return tuple(result)

    def first_tokens(self, text: str, n: int) -> str:
        return first_tokens(self.tokenizer, text, n)

    def close(self) -> None:
        self.model = None
        torch.cuda.empty_cache()

    def white_box(self) -> WhiteBoxHandle:
        return WhiteBoxHandle(self.model, self.tokenizer)
