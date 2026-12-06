"""Glue for the third-party libraries in ``third_party/``.

Every adapter that imports PandaGuard, AISafetyLab, PyRIT or AgentDojo must call
:func:`prepare_third_party` first. It does two things:

1. Silences third-party loggers. AISafetyLab logs full prompts and target responses at
   INFO through loguru (see docs/aisafetylab_audit.md §6). Raw generations can be harmful
   text and must never reach our logs.
2. Makes ``aisafetylab`` importable. Its source tree has no ``__init__.py``, so the editable
   install maps no modules. We add the submodule root to ``sys.path`` instead of patching it.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = REPO_ROOT / "third_party"

# Third-party loggers that may emit prompt or response text.
_QUIET_LOGURU = ("aisafetylab",)
_QUIET_STDLIB = ("panda_guard", "pyrit", "agentdojo", "httpx", "openai")

_prepared = False


def prepare_third_party() -> None:
    """Silence third-party loggers and fix import paths. Safe to call repeatedly."""
    global _prepared
    if _prepared:
        return

    aisafetylab_root = THIRD_PARTY / "AISafetyLab"
    if aisafetylab_root.is_dir() and str(aisafetylab_root) not in sys.path:
        sys.path.append(str(aisafetylab_root))

    try:
        from loguru import logger as loguru_logger
    except ImportError:
        pass
    else:
        for name in _QUIET_LOGURU:
            loguru_logger.disable(name)

    for name in _QUIET_STDLIB:
        logging.getLogger(name).setLevel(logging.WARNING)

    _prepared = True
