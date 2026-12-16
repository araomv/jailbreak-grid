"""Model backends: Hugging Face for white-box work, vLLM (later) for fast black-box generation."""

from jbl.models import hf_nnsight  # noqa: F401  (registers the backend)
