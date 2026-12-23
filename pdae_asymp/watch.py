"""The clock of a run: reports progress, and ends long steps when the time is over or the caller cancels."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
from inspect import signature
import time

from .results import SolveFailure, TaylorConfig

EVERY = 0.2  # seconds between two reports without news about the error


@dataclass(frozen=True)
class Progress:
    """How far a run is. What does not apply, or is not known yet, is None."""

    seconds: float
    degree: int | None = None  # of the polynomials that are being computed
    expansions: int | None = None  # polynomials in time so far, in a chain
    error: float | None = None  # estimated relative error of the best result so far


class Stopped(SolveFailure):
    """The time is over."""


class Cancelled(Stopped):
    """The progress function returned False before there was a result."""


class Watch:
    def __init__(self, cfg: TaylorConfig) -> None:
        self.begin = time.monotonic()
        self.seconds = cfg.max_seconds
        self.report, self.said = cfg.progress, 0.0
        self.state = Progress(0.0)
        self.limits: list[float] = []
        self.cancelled = self.late = False

    def note(self, **news) -> None:
        self.state = replace(self.state, **news)
        self.say(news.get("error") is not None)

    def say(self, at_once: bool = False) -> None:
        now = time.monotonic()
        if self.report is None or self.cancelled or not at_once and now - self.said < EVERY:
            return
        self.said = now
        self.state = replace(self.state, seconds=now - self.begin)
        self.cancelled = self.report(self.state) is False

    def check(self) -> None:
        self.say()
        if not self.limits:
            return
        if self.cancelled:
            raise Cancelled("cancelled")
        if time.monotonic() > self.limits[-1]:
            self.expire(self.limits[-1])
            raise Stopped("time limit reached")

    def expire(self, limit: float) -> None:
        """Remember that the time of the whole run, and not only the share of one attempt, was too short."""
        self.late = self.late or limit >= self.begin + 0.99 * self.seconds

    def reason(self) -> str | None:
        if self.cancelled:
            return "The run was cancelled; this is the best result until then."
        if self.late:
            return f"The run ended at its time limit of {self.seconds:g} s (max_seconds); more time may give a smaller error."
        return None


_running: ContextVar[Watch | None] = ContextVar("running", default=None)


@contextmanager
def watching(cfg: TaylorConfig | None) -> Iterator[Watch]:
    """The watch of this run; runs inside another one share its watch."""
    if (watch := _running.get()) is not None:
        yield watch
        return
    token = _running.set(watch := Watch(cfg or TaylorConfig()))
    try:
        yield watch
    except SolveFailure as exc:
        if watch.cancelled and not isinstance(exc, Cancelled):
            raise Cancelled("The run was cancelled before there was a result.") from exc
        raise
    finally:
        _running.reset(token)


@contextmanager
def until(deadline: float) -> Iterator[None]:
    """Let `tick` end the enclosed work at this time."""
    watch = _running.get()
    if watch is None:
        yield
        return
    watch.limits.append(min([deadline, *watch.limits[-1:]]))
    try:
        yield
    finally:
        watch.limits.pop()


def limited(function: Callable) -> Callable:
    """The same function, whose argument `deadline` ends it."""
    place = list(signature(function).parameters).index("deadline")

    @wraps(function)
    def run(*args, **kwargs):
        with until(kwargs["deadline"] if "deadline" in kwargs else args[place]):
            return function(*args, **kwargs)

    return run


def tick() -> None:
    """Called often within long steps."""
    if (watch := _running.get()) is not None:
        watch.check()


def note(**news) -> None:
    """Report news: `degree`, `expansions` or `error`."""
    if (watch := _running.get()) is not None:
        watch.note(**news)


def too_long(expected: float, deadline: float) -> bool:
    """Whether a step that takes about `expected` seconds would end long after the deadline."""
    if time.monotonic() + expected <= deadline + 0.5 * max(deadline - time.monotonic(), 0.0):
        return False
    if (watch := _running.get()) is not None:
        watch.expire(deadline)
    return True
