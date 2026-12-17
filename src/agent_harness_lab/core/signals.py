"""Signal handling shared by the evaluation lifecycle and the Harbor runner."""

from __future__ import annotations

import os
import signal
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


@contextmanager
def signals_ignored() -> Iterator[None]:
    """Cleanup must not be cut short by Ctrl-C or SIGTERM; one that arrives is delivered afterwards."""
    numbers = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    received: list[int] = []

    def hold(number: int, _frame: Any) -> None:
        received.append(number)

    try:
        before = {n: signal.signal(n, hold) for n in numbers}
    except ValueError:  # not the main thread
        yield
        return
    try:
        yield
    finally:
        for number, handler in before.items():
            signal.signal(number, signal.SIG_DFL if handler is None else handler)  # None: not set from Python
        if received:
            os.kill(os.getpid(), received[0])
