"""
Run a function over many inputs in worker processes.

:func:`parallelize` wraps a function so that it maps over an iterable with a
``multiprocessing`` pool. It counts only the CPUs this process may use (a
Slurm job's, not the whole node's).
"""

import logging
import multiprocessing
import os
from collections.abc import Callable
from functools import partial
from typing import Any

logger = logging.getLogger(__name__)


def _allowed_cpus() -> int:
    """
    Count the CPUs this process may run on.

    A batch job or ``taskset`` can limit a process to a few CPUs of a machine
    that has many; ``multiprocessing.cpu_count()`` counts them all.
    Where the system does not report the allowed CPUs (macOS and Windows), this
    is the machine's CPU count.
    """
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return multiprocessing.cpu_count()


def parallelize(func: Callable, workers: int = 1) -> Callable:
    """
    Parallelize a function across an iterable.

    Parameters
    ----------
    func : function
        The function to parallelize.
    workers : int, optional
        The number of worker processes. Uses the minimum of the number of
        items in the iterable and ``workers``, and never more than the CPUs
        this process may run on (a Slurm job's CPUs, not every CPU of the
        node; macOS and Windows count the machine's CPUs). ``-1`` uses all of
        those CPUs. Default is 1. ``0`` or a number below ``-1`` raises a
        ``ValueError``.

    Returns
    -------
    parallelized : function
        A function that will execute the input function in parallel across
        an iterable.

    Notes
    -----
    Use the call form only, binding the result to a new name::

        run = parallelize(func, workers=4)
        results = run(items)

    Don't use it as a decorator (``@parallelize``) or rebind the original
    name (``func = parallelize(func, 4)``): the worker processes find ``func``
    by its module-level name, so it then no longer pickles. ``func`` must be
    defined at module level (no lambdas or nested functions) for the same
    reason.

    See Also
    --------
    lair.noaa.CarbonTracker.molefractions : Opens its files in worker processes
        of its own (one at a time inside a worker of ``parallelize``); see the
        CarbonTracker example for the ``__main__`` guard a script needs.

    Examples
    --------
    ``func`` takes one item and is given each item of the iterable in turn; other
    arguments are passed to the returned function by keyword:

    >>> from lair.parallel import parallelize
    >>> def add(x, b=0):
    ...     return x + b
    >>> run = parallelize(add, workers=1)
    >>> run([1, 2, 3], b=10)
    [11, 12, 13]

    With ``workers=4``, a script puts ``func`` at module level and the call
    under ``if __name__ == "__main__":``, so that each worker can import the
    script without running the call again.
    """
    if workers != -1 and workers < 1:
        raise ValueError(
            f"workers must be at least 1, or -1 for every CPU, got {workers}"
        )
    func_name = func.__name__

    def parallelized(iterable, **kwargs) -> list[Any]:
        """
        Execute the input function in parallel across an iterable.

        Parameters
        ----------
        iterable : iterable
            The iterable to parallelize the function across.
        **kwargs : dict
            Additional keyword arguments to pass to the function.

        Returns
        -------
        results : list
            The results of the function applied to each item in the iterable.
        """
        # Materialize the iterable so generators work and len() is defined
        items = list(iterable)

        # Determine the number of processes to use
        cpu_count = _allowed_cpus()
        if workers == -1:
            processes = cpu_count
        elif workers > cpu_count:
            logger.warning(
                "%s processes requested, but this process may use only %d CPU(s).",
                workers,
                cpu_count,
            )
            processes = cpu_count
        else:
            processes = workers

        if processes > len(items):
            logger.info(
                "%s processes requested, but there are only %d items in the iterable.",
                workers,
                len(items),
            )
            processes = len(items)

        # If only one process is requested (or there is nothing to do),
        # execute the function sequentially
        if processes <= 1:
            logger.info("Executing %s sequentially...", func_name)
            results = [func(i, **kwargs) for i in items]
            return results

        logger.info(
            "Executing %s in parallel with %d processes...", func_name, processes
        )

        # Map the function across the items. The context manager terminates
        # the workers on exit, even when a worker raises.
        with multiprocessing.Pool(processes=processes) as pool:
            results = pool.map(func=partial(func, **kwargs), iterable=items)

        return results

    return parallelized
