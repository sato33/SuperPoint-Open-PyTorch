"""Small stderr-only progress reporting for public command line tools."""
from __future__ import annotations

import os
import sys
import time
from typing import Iterable, TypeVar

T = TypeVar("T")


def progress_iter(iterable: Iterable[T], progress: "Progress | None", label: str,
                  total: int | None = None) -> Iterable[T]:
    """Wrap an iterable with throttled progress updates when enabled."""
    return progress.iterate(iterable, label, total) if progress is not None else iterable


class Progress:
    """Report counts, elapsed time, rate and ETA to stderr without touching stdout."""

    def __init__(self, *, stream=None, interval: float | None = None):
        self.enabled = stream is not None or os.environ.get("SUPERPOINT_PROGRESS") != "0"
        self.stream = sys.stderr if stream is None else stream
        self.is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.interval = interval if interval is not None else (1.0 if self.is_tty else 10.0)

    @staticmethod
    def _duration(seconds: float) -> str:
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"

    def _write(self, text: str, *, final: bool = False) -> None:
        if not self.enabled:
            return
        try:
            if self.is_tty:
                self.stream.write("\r\x1b[K" + text + ("\n" if final else ""))
            else:
                self.stream.write(text + "\n")
            self.stream.flush()
        except (OSError, ValueError):
            # An unavailable progress stream must not change the operation's result.
            return

    def iterate(self, iterable: Iterable[T], label: str, total: int | None = None) -> Iterable[T]:
        task = self.task(label, total, unit="items")
        completed = 0
        try:
            for item in iterable:
                yield item
                completed += 1
                task.update(completed)
        except GeneratorExit:
            task.finish("stopped")
            raise
        except BaseException:
            task.finish("failed")
            raise
        task.finish()

    def note(self, message: str) -> None:
        self._write(message, final=True)

    def task(self, label: str, total: int | None = None, *, unit: str = "units") -> "ProgressTask":
        return ProgressTask(self, label, total, unit)


class ProgressTask:
    def __init__(self, progress: Progress, label: str, total: int | None, unit: str):
        self.progress, self.label, self.total, self.unit = progress, label, total, unit
        self.started = self.last = time.monotonic()
        self.completed = 0
        self.initial = 0
        self.detail = None
        self.closed = False
        total_text = f" ({total:,} {unit})" if total is not None else ""
        progress.note(f"{label}: started{total_text}")

    def resume_at(self, completed: int) -> None:
        self.initial = self.completed = completed

    def update(self, completed: int, detail: str | None = None) -> None:
        self.completed = completed
        if detail is not None:
            self.detail = detail
        if self.closed or (self.total is not None and completed >= self.total):
            return
        now = time.monotonic()
        if now - self.last < self.progress.interval:
            return
        elapsed = now - self.started
        rate = (completed - self.initial) / elapsed if elapsed > 0 else 0.0
        fields = [f"{self.label}: {completed:,}" + (f" / {self.total:,}" if self.total is not None else ""),
                  f"elapsed {self.progress._duration(elapsed)}"]
        if self.total is not None and self.total > 0:
            fields.append(f"{completed / self.total:.1%}")
        if rate:
            fields.append(f"{rate:.1f} {self.unit}/s")
        if self.total is not None and rate:
            fields.append(f"ETA {self.progress._duration(max(0, self.total - completed) / rate)}")
        if self.detail:
            fields.append(self.detail)
        self.progress._write(" | ".join(fields))
        self.last = now

    def finish(self, status: str = "completed") -> None:
        if self.closed:
            return
        if status == "completed" and self.total is not None and self.completed != self.total:
            status = "incomplete"
        elapsed = time.monotonic() - self.started
        rate = (self.completed - self.initial) / elapsed if elapsed > 0 else 0.0
        total_text = f" / {self.total:,}" if self.total is not None else ""
        percent_text = f" ({self.completed / self.total:.1%})" if self.total is not None and self.total > 0 else ""
        rate_text = f" | {rate:.1f} {self.unit}/s" if rate else ""
        detail_text = f" | {self.detail}" if self.detail else ""
        self.progress._write(f"{self.label}: {status} {self.completed:,}{total_text}{percent_text} | elapsed "
                             f"{self.progress._duration(elapsed)}{rate_text}{detail_text}", final=True)
        self.closed = True

    def __enter__(self) -> "ProgressTask":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self.finish("failed" if exc_type is not None else "completed")
        return False
