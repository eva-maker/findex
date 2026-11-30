import functools
import logging
import time
from collections.abc import Callable

log = logging.getLogger(__name__)


def timed[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Log how long a function took (even if it raised).

    [**P, R] is a PEP 695 generic: P is the "parameter list"
    of the wrapped function, R is its result. Thanks to this pyright knows
    that @timed keeps the function signature.
    """

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            name = getattr(fn, "__name__", repr(fn))
            log.debug("%s took %.1f ms", name, (time.perf_counter() - t0) * 1000)

    return wrapper
