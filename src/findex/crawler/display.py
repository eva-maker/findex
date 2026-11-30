"""Live crawler display (rich): counters are read from CrawlStats, which the crawler updates."""

from rich.table import Table

from findex.crawler.crawl import CrawlStats


def render_stats(stats: CrawlStats, max_pages: int) -> Table:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold")
    table.add_column(justify="right")
    table.add_row("Pages fetched", f"{stats.fetched} / {max_pages}")
    table.add_row("Pages per second", f"{stats.pages_per_second:.1f}")
    table.add_row("Requests in flight", str(stats.in_flight))
    table.add_row("Errors", str(stats.errors))
    table.add_row("Retries (429/5xx/timeout)", str(stats.retries))
    table.add_row("Disallowed by robots.txt", str(stats.robots_skipped))
    table.add_row("Queue", f"{stats.queue_depth} (seen {stats.seen})")
    table.add_row("Elapsed", f"{stats.elapsed:.1f} s")
    return table
