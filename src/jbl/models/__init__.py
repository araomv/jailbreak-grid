"""Model backends: Hugging Face for white-box work, vLLM for fast black-box generation."""

from jbl.models import hf_nnsight, vllm  # noqa: F401  (registers the backends)
