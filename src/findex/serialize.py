"""Index persistence: pickle (default) or JSON.

pickle is convenient (it serializes arbitrary Python objects, our dataclasses included, without
boilerplate) but unsafe to load from an untrusted source: unpickling can execute arbitrary code
embedded in the file (Python calls __reduce__/__setstate__ during load, and a crafted file can make
that call do anything, including os.system(...)). Only load pickle files you built yourself or whose
source you fully trust.

JSON is the safer, readable alternative: it can only represent plain data
(dict/list/str/int/float/bool/None), so loading it cannot execute code. Posting/DocMeta dataclasses
are not JSON-serializable directly, so they are converted to plain dicts and lists on save and
restored as dataclasses on load.
"""

import json
import logging
import pickle
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from findex.models import DocMeta, Index, Posting
from findex.timing import timed

log = logging.getLogger(__name__)


class IndexLoadError(Exception):
    """The index could not be loaded: the file is missing or broken.

    An expected error: the CLI shows it as one line, without a traceback.
    """


def save_pickle(index: Index, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(index, f)


def load_pickle(path: Path) -> Index:
    with open(path, "rb") as f:
        obj: object = pickle.load(f)
    # pickle.load returns Any; isinstance narrows the type to Index
    # and rejects a file that contains something else.
    if not isinstance(obj, Index):
        raise IndexLoadError(f"{path}: the file does not contain a findex index")
    return obj


def save_json(index: Index, path: Path) -> None:
    def plain(p: Posting) -> list[int | list[int]]:
        row: list[int | list[int]] = [p.doc_id, p.freq]
        if p.positions:
            row.append(list(p.positions))  # positions as the third element, if present
        return row

    plain_postings = {term: [plain(p) for p in plist] for term, plist in index.items()}
    plain_doc_meta = {
        str(m.doc_id): {"doc_id": m.doc_id, "path": str(m.path), "length": m.length}
        for m in index.docs()
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"postings": plain_postings, "doc_meta": plain_doc_meta}, f)


def load_json(path: Path) -> Index:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    postings = {
        term: [Posting(d, fr, tuple(rest[0]) if rest else ()) for d, fr, *rest in plist]
        for term, plist in data["postings"].items()
    }
    doc_meta = {
        int(k): DocMeta(doc_id=m["doc_id"], path=Path(m["path"]), length=m["length"])
        for k, m in data["doc_meta"].items()
    }
    return Index(postings, doc_meta)


def save_index(index: Index, path: Path) -> None:
    if path.suffix == ".json":
        save_json(index, path)
    else:
        save_pickle(index, path)
    log.info("index saved: %s (%d bytes)", path, path.stat().st_size)


@timed
def load_index(path: Path) -> Index:
    if not path.is_file():
        raise IndexLoadError(f"index file not found: {path}")
    try:
        if path.suffix == ".json":
            return load_json(path)
        return load_pickle(path)
    except IndexLoadError:
        raise
    except Exception as error:
        # Any other format problem (truncated file, foreign bytes, another version of
        # the classes) means the same thing to the user: this file is not an index.
        raise IndexLoadError(
            f"{path}: the index file is corrupted or has an unknown format"
        ) from error


@contextmanager
def open_index(path: Path) -> Generator[Index]:
    """with open_index(p) as ix: ... closes the index on exit, guaranteed,
    even if the with block raises or returns."""
    index = load_index(path)
    try:
        yield index  # everything before yield is __enter__
    finally:
        index.close()  # everything after it is __exit__
