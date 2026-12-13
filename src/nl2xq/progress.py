"""Progress lines for long runs (``nl2xq run``).

Messages go to the ``nl2xq`` logger. The command line turns it on
(:func:`setup_logging`); in notebooks and tests it stays silent unless the user
configures logging.
"""
from __future__ import annotations

import logging
import sys
import time

log = logging.getLogger("nl2xq")


def setup_logging(level: int = logging.INFO) -> None:
    """Timestamped ``nl2xq`` messages on stderr, without other libraries' INFO noise."""
    if any(getattr(h, "_nl2xq", False) for h in log.handlers):
        return
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    h._nl2xq = True  # type: ignore[attr-defined]
    log.addHandler(h)
    log.setLevel(level)
    log.propagate = False


def _fmt_s(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


class Progress:
    """``update(n)`` logs at most every ``every`` seconds, plus a final line."""

    def __init__(self, total: int, label: str, every: float = 60.0, unit: str = "prompts",
                 initial: int = 0, announce: bool = True) -> None:
        self.total, self.label, self.every, self.unit = total, label, every, unit
        self.done, self.start, self.extra = initial, initial, ""
        self.t0 = self.last = time.time()
        if announce and log.isEnabledFor(logging.INFO) and total and not initial:
            log.info(f"{label}: {total} {unit}")

    def update(self, n: int = 1, extra: str = "") -> None:
        self.done += n
        self.extra = extra
        now = time.time()
        if self.done >= self.total or now - self.last >= self.every:
            self.last = now
            el = now - self.t0
            msg = f"{self.label}: {self.done}/{self.total} {self.unit}, {_fmt_s(el)} elapsed"
            new = self.done - self.start          # rate from this session only (resumed runs)
            if self.done < self.total and new > 0:
                msg += f", ~{_fmt_s(el / new * (self.total - self.done))} left"
            if extra:
                msg += f" ({extra})"
            log.info(msg)
