"""Run a search many times so the profiler collects enough samples.

Run: uv run python scripts/profile_search.py index.bin data/raw "war OR money OR gold" 200
The index is loaded once, then the same call as in the web service is repeated.
"""

import sys
from pathlib import Path

from findex.serialize import load_index
from findex.store import FileStore
from findex.web.service import run_search


def main() -> None:
    index = load_index(Path(sys.argv[1]))
    store = FileStore(index, Path(sys.argv[2]))
    query = sys.argv[3]
    repeat = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    for _ in range(repeat):
        run_search(index, store, query, 10, 1, "bm25")


main()
