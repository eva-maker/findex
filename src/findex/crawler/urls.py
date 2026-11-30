"""URL canonicalization and domain checks.

Two URLs pointing to the same page must have the same form, otherwise the ``seen``
set will not prevent fetching it twice. Canonical form:

  * lowercase scheme and host, default port (80/443) removed;
  * the ``#`` fragment is dropped (the server never sees it);
  * empty path -> ``/``, trailing slash removed (except for the root);
  * query parameters sorted by name.
"""

from collections.abc import Collection
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

_DEFAULT_PORTS = {"http": 80, "https": 443}

# Extensions that are clearly not HTML: such URLs are not even requested.
_SKIP_SUFFIXES = (
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".ico", ".pdf", ".zip", ".gz",
    ".tar", ".mp3", ".mp4", ".avi", ".css", ".js", ".json", ".xml", ".woff", ".woff2",
)  # fmt: skip


def canonicalize(url: str, base: str | None = None) -> str | None:
    """Canonical form of a URL; None if it is not an http(s) URL.

    ``base`` is needed for relative links (``../a.html``).
    """
    try:
        parts = urlsplit(urljoin(base, url) if base is not None else url)
        host = parts.hostname
        port = parts.port
    except ValueError:  # e.g. "http://[bad" or a non-numeric port
        return None
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS or not host:
        return None

    netloc = f"[{host}]" if ":" in host else host  # IPv6 goes back into square brackets
    if port is not None and port != _DEFAULT_PORTS[scheme]:
        netloc = f"{netloc}:{port}"

    path = parts.path or "/"
    if len(path) > 1:
        path = path.rstrip("/") or "/"
    query = urlencode(sorted(parse_qsl(parts.query, keep_blank_values=True)))
    return urlunsplit((scheme, netloc, path, query, ""))


def host_of(url: str) -> str:
    """``host[:port]`` of a canonical URL: the key for per-host limits and the robots.txt cache."""
    return urlsplit(url).netloc


def looks_like_page(url: str) -> bool:
    """False for URLs that clearly point to an image, archive or script."""
    return not urlsplit(url).path.lower().endswith(_SKIP_SUFFIXES)


def in_allowed_domains(url: str, domains: Collection[str], *, subdomains: bool = True) -> bool:
    """The host matches an allowed domain (or, with ``subdomains``, one of its subdomains)."""
    host = urlsplit(url).hostname or ""
    return any(host == d or (subdomains and host.endswith("." + d)) for d in domains)
