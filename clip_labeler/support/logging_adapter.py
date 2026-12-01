import logging
import os
from pathlib import Path


def get_logger(name: str):
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(os.environ.get("CLIP_LABELER_LOG_LEVEL", "INFO").upper())
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
        logger.addHandler(handler)
    return ClipLabelerLogger(logger)


class ClipLabelerLogger:
    def __init__(self, logger):
        self._logger = logger

    def bind(self, **_kwargs):
        return self

    def _emit(self, method, message, *args, **kwargs):
        kwargs.pop("exception", None)
        return getattr(self._logger, method)(str(message), *args, **kwargs)

    def debug(self, message, *args, **kwargs):
        return self._emit("debug", message, *args, **kwargs)

    def info(self, message, *args, **kwargs):
        return self._emit("info", message, *args, **kwargs)

    def warning(self, message, *args, **kwargs):
        return self._emit("warning", message, *args, **kwargs)

    def error(self, message, *args, **kwargs):
        return self._emit("error", message, *args, **kwargs)
