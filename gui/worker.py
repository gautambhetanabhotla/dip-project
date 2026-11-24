"""Background computation with "latest request wins" semantics.

While the user drags the source patch, requests arrive faster than they can be
solved; only the most recent one matters, so pending requests are replaced
instead of queued.
"""

from __future__ import annotations

import threading
import traceback
from typing import Any, Callable

from PySide6.QtCore import QThread, Signal


class ComputeWorker(QThread):
    finished_job = Signal(int, object)  # job id, result
    failed_job = Signal(int, str)  # job id, error message

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._cond = threading.Condition()
        self._job: tuple[int, Callable[[], Any]] | None = None
        self._stopping = False
        self._busy = False

    @property
    def busy(self) -> bool:
        with self._cond:
            return self._busy or self._job is not None

    def submit(self, job_id: int, fn: Callable[[], Any]) -> None:
        with self._cond:
            self._job = (job_id, fn)
            self._cond.notify()

    def stop(self) -> None:
        with self._cond:
            self._stopping = True
            self._cond.notify()
        self.wait()

    def run(self) -> None:  # executed in the worker thread
        while True:
            with self._cond:
                while self._job is None and not self._stopping:
                    self._cond.wait()
                if self._stopping:
                    return
                job_id, fn = self._job
                self._job = None
                self._busy = True
            try:
                result = fn()
            except Exception as exc:  # noqa: BLE001 - report everything to the UI
                message = str(exc) if isinstance(exc, ValueError) else traceback.format_exc()
                self.failed_job.emit(job_id, message)
            else:
                self.finished_job.emit(job_id, result)
            finally:
                with self._cond:
                    self._busy = False
