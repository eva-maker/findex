"""One polite request: timeout, retries with exponential backoff + jitter, Retry-After.

Retry rules:
  * retry only 429, 5xx and timeouts, at most ``max_retries`` (3) times;
  * never retry other 4xx or redirect loops (not temporary errors);
  * wait = max(backoff, Retry-After) + jitter, where backoff = min(cap, base * 2**attempt);
  * if the server asks to wait longer than ``max_wait``, give up at once.

``sleep`` and ``rng`` are injectable: tests do not really wait and can check exact numbers.
"""

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Final

import httpx

log = logging.getLogger(__name__)

RETRY_STATUSES: Final = frozenset({429})  # plus all 5xx, see is_retryable_status
HTML_TYPES: Final = ("text/html", "application/xhtml+xml", "text/plain")


@dataclass(frozen=True, slots=True)
class FetchResult:
    """Outcome for one URL (after all retries): what goes to crawl.log and the stats."""

    url: str
    status: int | None  # None: no response (timeout, redirect loop, connection failure)
    final_url: str  # after redirects
    body: str | None  # text, if the response is 200 and HTML/text
    bytes: int
    elapsed: float  # seconds, including all retries and waits
    attempts: int
    error: str | None = None  # "timeout", "redirect_loop", "http_404", "not_html", ...

    @property
    def ok(self) -> bool:
        return self.error is None and self.body is not None


def is_retryable_status(status: int) -> bool:
    return status in RETRY_STATUSES or 500 <= status < 600


def parse_retry_after(value: str | None, now: datetime | None = None) -> float | None:
    """Retry-After is either seconds or an HTTP date; an invalid value -> None."""
    if value is None:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except TypeError, ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - (now or datetime.now(UTC))).total_seconds())


def backoff_delay(attempt: int, *, base: float, cap: float) -> float:
    """Delay before retry number ``attempt`` (0, 1, 2...): base, 2*base, 4*base..., at most cap."""
    return min(cap, base * 2**attempt)


async def fetch(
    client: httpx.AsyncClient,
    url: str,
    *,
    timeout: float = 10.0,
    max_retries: int = 3,
    backoff_base: float = 0.5,
    backoff_cap: float = 8.0,
    jitter: float = 0.25,
    max_wait: float = 30.0,
    max_bytes: int = 2_000_000,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: random.Random | None = None,
) -> FetchResult:
    """Fetch ``url``. Network failures do not raise: they end up in the ``error`` field."""
    rand = rng or random.Random()
    started = asyncio.get_running_loop().time()
    attempt = 0
    while True:
        status: int | None = None
        error: str | None = None
        retry_after: float | None = None
        body: str | None = None
        size = 0
        final_url = url
        try:
            async with asyncio.timeout(timeout):
                response = await client.get(
                    url, timeout=None
                )  # timing is handled by asyncio.timeout
            status = response.status_code
            final_url = str(response.url)
            size = len(response.content)
            if status == 200:
                kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
                if kind and kind not in HTML_TYPES:
                    error = "not_html"
                elif size > max_bytes:
                    error = "too_big"
                else:
                    body = response.text
            else:
                error = f"http_{status}"
                retry_after = parse_retry_after(response.headers.get("retry-after"))
        except TimeoutError:
            error = "timeout"
        except httpx.TooManyRedirects:
            error = "redirect_loop"
        except httpx.HTTPError as exc:  # connection refused or reset, invalid response
            error = f"{type(exc).__name__}"

        retryable = error == "timeout" or (status is not None and is_retryable_status(status))
        if error is None or not retryable or attempt >= max_retries:
            elapsed = asyncio.get_running_loop().time() - started
            return FetchResult(url, status, final_url, body, size, elapsed, attempt + 1, error)

        wait = max(backoff_delay(attempt, base=backoff_base, cap=backoff_cap), retry_after or 0.0)
        if wait > max_wait:
            log.warning(
                "%s: the server asks to wait %.0f s (> %.0f), giving up", url, wait, max_wait
            )
            elapsed = asyncio.get_running_loop().time() - started
            return FetchResult(
                url, status, final_url, None, size, elapsed, attempt + 1, "retry_after_too_long"
            )
        wait += rand.uniform(0.0, jitter)
        log.info(
            "retry %s: attempt %d/%d failed (%s), waiting %.2f s%s",
            url,
            attempt + 1,
            max_retries + 1,
            error,
            wait,
            f", Retry-After={retry_after:g}" if retry_after is not None else "",
        )
        await sleep(wait)
        attempt += 1
