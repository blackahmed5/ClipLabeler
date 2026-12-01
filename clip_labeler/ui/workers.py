from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QCoreApplication, QObject, QRunnable, Signal, Slot


logger = logging.getLogger("clip_labeler.workers")


class WorkerSignals(QObject):
    completed = Signal(object)
    failed = Signal(object)
    progress = Signal(object)


class FunctionWorker(QRunnable):
    def __init__(
        self,
        function: Callable[..., Any],
        *args: Any,
        task_context: Any = None,
        with_progress: bool = False,
        **kwargs: Any,
    ):
        super().__init__()
        self.function = function
        self.args = args
        self.kwargs = kwargs
        self.task_context = task_context
        self.with_progress = with_progress
        self.signals = WorkerSignals(QCoreApplication.instance())

    @Slot()
    def run(self) -> None:
        started = time.monotonic()
        logger.info(
            "Background task started context=%r thread=%s.",
            self.task_context,
            threading.get_ident(),
        )
        try:
            if self.with_progress:
                result = self.function(
                    *self.args,
                    progress_callback=self.signals.progress.emit,
                    **self.kwargs,
                )
            else:
                result = self.function(*self.args, **self.kwargs)
            logger.info(
                "Background task completed context=%r thread=%s elapsed_seconds=%.3f.",
                self.task_context,
                threading.get_ident(),
                time.monotonic() - started,
            )
            self.signals.completed.emit(result)
        except Exception as error:
            logger.exception(
                "Background task failed context=%r thread=%s elapsed_seconds=%.3f.",
                self.task_context,
                threading.get_ident(),
                time.monotonic() - started,
            )
            self.signals.failed.emit(
                (self.task_context, f"{type(error).__name__}: {error}")
            )
