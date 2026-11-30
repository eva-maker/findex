"""Build the index in one thread without a progress bar, for a clean cProfile profile.

Run: uv run python -m cProfile -o docs/index.prof scripts/profile_index.py data/raw
"""

import sys
from pathlib import Path

from findex.index import build_index


def main() -> None:
    build_index(Path(sys.argv[1]))


main()
