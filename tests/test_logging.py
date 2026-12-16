"""No prompt or response text may reach our logs (README ground rules; AISafetyLab audit §6)."""

import logging

from loguru import logger as loguru_logger

from jbl._thirdparty import prepare_third_party

SECRET = "SECRET-PAYLOAD-123"


def _log_as(module_name: str, message: str) -> None:
    """Call loguru from code whose __name__ is `module_name`, the way AISafetyLab's modules do."""
    exec("logger.info(msg)", {"__name__": module_name, "logger": loguru_logger, "msg": message})


def test_aisafetylab_loguru_output_is_silenced():
    captured: list[str] = []
    sink = loguru_logger.add(captured.append, level="DEBUG")
    try:
        prepare_third_party()
        _log_as("aisafetylab.models.local_model", SECRET)
        _log_as("some_other_module", "visible")
    finally:
        loguru_logger.remove(sink)
    assert not any(SECRET in line for line in captured)
    assert any("visible" in line for line in captured)  # the sink works; only aisafetylab is off


def test_third_party_stdlib_loggers_drop_info(caplog):
    prepare_third_party()
    with caplog.at_level(logging.DEBUG):
        for name in ("panda_guard.llms.hf", "pyrit.prompt_target", "agentdojo", "httpx", "openai"):
            logging.getLogger(name).info(SECRET)
    assert SECRET not in caplog.text
