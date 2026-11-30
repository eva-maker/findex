"""Async crawler: URL queue, workers in a TaskGroup, limits, politeness.

Flow:

    seeds -> frontier (Queue) -> N workers -> fetch -> parse -> new URLs -> frontier
                                                  \\-> out (Queue) -> async generator crawl() -> Page

* One semaphore for ALL requests (``concurrency``) and one per host (``per_host``). They are
  always acquired in the same order (host -> delay -> global), so there is no deadlock.
* At least ``delay`` seconds pass between the starts of requests to one host
  (or the robots.txt Crawl-delay, if larger).
* ``seen`` keeps the same canonical URL from being queued twice.
* There are twice as many workers as ``concurrency``: a worker waiting for a host limit does
  not take a slot of the global limit; only the semaphore does.
* No tokenization or indexing here: they run outside the event loop (see ``findex index``).
"""

import asyncio
import logging
import ssl
import time
from collections.abc import AsyncGenerator, Collection
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from urllib.parse import urlsplit

import httpx

from findex.crawler.fetch import FetchResult, fetch
from findex.crawler.parse import parse_html
from findex.crawler.robots import RobotsCache
from findex.crawler.urls import canonicalize, host_of, in_allowed_domains, looks_like_page

log = logging.getLogger(__name__)
access = logging.getLogger(__name__ + ".access")  # one line per URL -> crawl.log

DEFAULT_CONTACT = "https://github.com/eva-maker/findex"


def make_user_agent(contact: str = DEFAULT_CONTACT, version: str = "0.6") -> str:
    """An honest User-Agent: who we are and whom to contact if the crawler causes trouble."""
    return f"findex-crawler/{version} (+{contact})"


@dataclass(frozen=True, slots=True)
class Page:
    url: str
    title: str
    text: str
    fetched_at: str  # ISO 8601, UTC


@dataclass(slots=True)
class CrawlStats:
    """Counters for the live display; the crawler updates them, the caller reads them."""

    fetched: int = 0  # pages handed to the consumer
    errors: int = 0  # URLs that failed (after all retries)
    retries: int = 0  # extra attempts (429, 5xx, timeout)
    robots_skipped: int = 0  # disallowed by robots.txt
    in_flight: int = 0  # requests waiting for a response right now
    queue_depth: int = 0  # URLs in the queue
    seen: int = 0  # distinct URLs seen
    started: float = field(default_factory=time.perf_counter)

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    @property
    def pages_per_second(self) -> float:
        return self.fetched / self.elapsed if self.elapsed > 0 else 0.0


class Limiter:
    """Global semaphore + per-host semaphore + minimum delay between request starts per host."""

    def __init__(self, concurrency: int, per_host: int, delay: float) -> None:
        self._global = asyncio.Semaphore(concurrency)
        self._per_host = per_host
        self._delay = delay
        self._host_sems: dict[str, asyncio.Semaphore] = {}
        self._host_delay: dict[str, float] = {}
        self._next_start: dict[str, float] = {}

    def set_host_delay(self, host: str, delay: float) -> None:
        """Delay for a host: the larger of the configured one and the robots.txt Crawl-delay."""
        self._host_delay[host] = max(self._delay, delay)

    async def _pause(self, host: str) -> None:
        loop = asyncio.get_running_loop()
        now = loop.time()
        start = max(now, self._next_start.get(host, 0.0))
        self._next_start[host] = start + self._host_delay.get(host, self._delay)
        if start > now:
            await asyncio.sleep(start - now)  # asyncio.sleep: the event loop stays free meanwhile

    @asynccontextmanager
    async def slot(self, host: str) -> AsyncGenerator[None]:
        sem = self._host_sems.setdefault(host, asyncio.Semaphore(self._per_host))
        async with sem:
            await self._pause(host)
            async with self._global:
                yield


def _log_result(result: FetchResult) -> None:
    access.info(
        "%s status=%s bytes=%d ms=%.0f attempts=%d%s",
        result.url,
        result.status if result.status is not None else "-",
        result.bytes,
        result.elapsed * 1000,
        result.attempts,
        f" error={result.error}" if result.error else "",
    )


async def crawl(
    seeds: Collection[str],
    *,
    max_pages: int,
    concurrency: int = 10,
    per_host: int = 2,
    allowed_domains: Collection[str] | None = None,
    delay: float = 0.0,
    timeout: float = 10.0,
    backoff_base: float = 0.5,
    user_agent: str | None = None,
    stats: CrawlStats | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncGenerator[Page]:
    """Crawl a site from ``seeds`` and yield pages one by one as soon as they are fetched.

    Stops after ``max_pages`` pages or when the queue is exhausted. If the consumer stops
    iterating early (``break``), workers are cancelled and the client is closed.
    """
    if max_pages < 1 or concurrency < 1 or per_host < 1:
        raise ValueError("max_pages, concurrency and per_host must be at least 1")
    stats = stats if stats is not None else CrawlStats()
    agent = user_agent or make_user_agent()

    start_urls = [c for seed in seeds if (c := canonicalize(seed)) is not None]
    # Without an explicit list, stay on the seed hosts (subdomains only if explicitly allowed).
    subdomains = bool(allowed_domains)
    domains = (
        set(allowed_domains)
        if allowed_domains
        else {urlsplit(u).hostname or "" for u in start_urls}
    )

    frontier: asyncio.Queue[str] = asyncio.Queue()
    out: asyncio.Queue[Page | None] = asyncio.Queue()
    seen: set[str] = set()
    for url in start_urls:
        if url not in seen:
            seen.add(url)
            frontier.put_nowait(url)
    stats.seen = len(seen)
    stats.queue_depth = frontier.qsize()

    limiter = Limiter(concurrency, per_host, delay)

    # Creating the client is expensive: TLS certificates are loaded and proxy environment
    # variables are checked. Measured with asyncio debug: the TLS context blocked the loop for
    # ~0.76 s and the rest of the constructor for ~0.1 s. So the client is built in a thread.
    def make_client() -> httpx.AsyncClient:
        verify: ssl.SSLContext | bool = (
            True if transport is not None else httpx.create_ssl_context()
        )
        return httpx.AsyncClient(
            headers={"User-Agent": agent},
            verify=verify,
            follow_redirects=True,
            max_redirects=5,
            transport=transport,
            timeout=None,  # timeouts are handled by asyncio.timeout in fetch
        )

    built = time.perf_counter()
    client = await asyncio.to_thread(make_client)
    log.info(
        "HTTP client created in %.0f ms (in a thread, the event loop stays free)",
        (time.perf_counter() - built) * 1000,
    )

    async with client:
        robots = RobotsCache(
            client, agent, slot=limiter.slot, timeout=timeout, backoff_base=backoff_base
        )

        async def process(url: str) -> None:
            if not await robots.allowed(url):
                stats.robots_skipped += 1
                access.info("%s SKIP robots.txt", url)
                return
            host = host_of(url)
            limiter.set_host_delay(host, await robots.crawl_delay(url))
            async with limiter.slot(host):
                stats.in_flight += 1
                try:
                    result = await fetch(client, url, timeout=timeout, backoff_base=backoff_base)
                finally:
                    stats.in_flight -= 1
            stats.retries += result.attempts - 1
            _log_result(result)
            if not result.ok or result.body is None:
                stats.errors += 1
                return

            final = canonicalize(result.final_url) or url
            if final != url:  # redirect: remember the final URL too
                if final in seen or not in_allowed_domains(final, domains, subdomains=subdomains):
                    return
                seen.add(final)
            # Relative links are resolved against the real URL (with its slash), not the canonical one:
            # "/docs/" + "a.html" = "/docs/a.html", but "/docs" + "a.html" = "/a.html".
            parsed = parse_html(result.body, result.final_url)
            for link in parsed.links:
                if (
                    link not in seen
                    and looks_like_page(link)
                    and in_allowed_domains(link, domains, subdomains=subdomains)
                ):
                    seen.add(link)
                    frontier.put_nowait(link)
            stats.seen = len(seen)
            stats.queue_depth = frontier.qsize()
            fetched_at = datetime.now(UTC).isoformat(timespec="seconds")
            out.put_nowait(Page(final, parsed.title, parsed.text, fetched_at))

        async def worker() -> None:
            while True:
                url = await frontier.get()
                stats.queue_depth = frontier.qsize()
                try:
                    await process(url)
                finally:
                    frontier.task_done()

        async def finish() -> None:
            await frontier.join()  # the queue is empty and no URL is being processed
            out.put_nowait(None)

        async def supervise() -> None:
            """Workers live in a TaskGroup: one failure cancels the rest and propagates.

            The TaskGroup is opened in a separate task, not in the generator: `yield` inside
            `async with TaskGroup` breaks when the consumer simply stops iterating (aclose
            throws GeneratorExit into the group, which wraps it in an ExceptionGroup).
            """
            try:
                async with asyncio.TaskGroup() as group:
                    for _ in range(concurrency * 2):
                        group.create_task(worker())
                    group.create_task(finish())
            finally:
                out.put_nowait(None)  # whatever happened, wake up the consumer

        runner = asyncio.create_task(supervise())
        try:
            while (page := await out.get()) is not None:
                stats.fetched += 1
                yield page
                if stats.fetched >= max_pages:
                    break
        finally:  # shutdown: on max_pages, on the consumer's break, or after a worker error
            runner.cancel()
            await asyncio.wait([runner])
        if runner.done() and not runner.cancelled() and (error := runner.exception()) is not None:
            raise error
