"""
Tools for code development.

:func:`public_attrs` lists an object's public names; :class:`Timer` times a
block of code.
"""

import time
from collections.abc import Callable
from contextlib import ContextDecorator
from dataclasses import dataclass, field
from typing import Any, ClassVar

__all__ = ["Timer", "public_attrs"]


def public_attrs(obj: object) -> list[str]:
    """
    Return a list of public attributes of an object.

    Parameters
    ----------
    obj : object
        Object to get the public attributes of.

    Returns
    -------
    list[str]
        List of public attributes.

    See Also
    --------
    dir : Lists every name, private ones included.

    Examples
    --------
    >>> from lair.dev import public_attrs
    >>> class Site:
    ...     name = "SLC"
    ...     _cache = {}
    >>> public_attrs(Site())
    ['name']
    """
    return [a for a in dir(obj) if not a.startswith("_")]


@dataclass
class Timer(ContextDecorator):
    """
    Time your code using a class, context manager, or decorator

    https://realpython.com/python-timer

    Parameters
    ----------
    name : str, optional
        A name to add the elapsed times up under, in the class's ``timers``
        dict (shared by every Timer). By default None: not recorded.
    text : str, optional
        The message reported when the timer stops, formatted with the elapsed
        seconds. By default ``"Elapsed time: {:0.4f} seconds"``.
    logger : Callable[[str], None] | None, optional
        The function that reports the message, by default ``print``. None
        reports nothing.

    See Also
    --------
    Timer.start : Start it by hand.
    Timer.stop : Stop it by hand.

    Examples
    --------
    As a context manager:

    >>> from lair.dev import Timer
    >>> with Timer(text="took {:.0f} s"):
    ...     total = sum(range(1000))
    took 0 s

    By hand, without a report:

    >>> timer = Timer(logger=None)
    >>> timer.start()
    >>> elapsed = timer.stop()
    >>> elapsed >= 0
    True
    """

    timers: ClassVar[dict[str, float]] = {}
    name: str | None = None
    text: str = "Elapsed time: {:0.4f} seconds"
    logger: Callable[[str], None] | None = print
    _start_time: float | None = field(default=None, init=False, repr=False)

    class TimerError(Exception):
        """A custom exception used to report errors in use of Timer class"""

        pass

    def __post_init__(self) -> None:
        """Add the timer to the dict of timers."""
        if self.name:
            self.timers.setdefault(self.name, 0)

    def start(self) -> None:
        """
        Start a new timer

        Raises
        ------
        Timer.TimerError
            If the timer is already running.

        See Also
        --------
        Timer.stop : Stop it and report the time.
        """
        if self._start_time is not None:
            raise Timer.TimerError("Timer is running. Use .stop() to stop it")

        self._start_time = time.perf_counter()

    def stop(self) -> float:
        """
        Stop the timer, and report the elapsed time

        Returns
        -------
        float
            The elapsed time, in seconds. It is also added to ``timers`` under
            the timer's ``name``, if it has one.

        Raises
        ------
        Timer.TimerError
            If the timer is not running.

        See Also
        --------
        Timer.start : Start it.
        """
        if self._start_time is None:
            raise Timer.TimerError("Timer is not running. Use .start() to start it")

        # Calculate elapsed time
        elapsed_time = time.perf_counter() - self._start_time
        self._start_time = None

        # Report elapsed time
        if self.logger:
            self.logger(self.text.format(elapsed_time))
        if self.name:
            self.timers[self.name] = self.timers.get(self.name, 0) + elapsed_time

        return elapsed_time

    def reset_timers(self):
        """
        Reset class timers

        Empties ``timers``, the elapsed times of every named Timer.

        See Also
        --------
        Timer.stop : Adds to them.
        """
        # Clear in place: existing Timer instances share this dict
        Timer.timers.clear()

    def __enter__(self) -> "Timer":
        """Start a new timer as a context manager"""
        self.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        """Stop the context manager timer"""
        self.stop()
