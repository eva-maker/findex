"""Slow checks on the real corpus (20 Gutenberg books).

data/raw is not in git, so CI skips these tests.
Locally: `uv run pytest -m slow`; without them: `uv run pytest -m "not slow"`.
"""

from pathlib import Path

import pytest

from findex.index import build_index
from findex.ranking import search

CORPUS = Path("data/raw")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not CORPUS.is_dir(), reason="no data/raw (the corpus is not in the repository)"
    ),
]


def test_numbers_from_the_readme() -> None:
    index = build_index(CORPUS)
    assert index.num_docs == 20
    assert len(index) == 57_901  # unique terms
    assert sum(p.freq for p in index["the"]) == 84_084


def test_ranked_search_finds_the_war_books() -> None:
    index = build_index(CORPUS)
    titles = [r.title for r in search(index, "war", k=3)]
    assert any("peloponnesian" in t or "lysistrata" in t for t in titles)
