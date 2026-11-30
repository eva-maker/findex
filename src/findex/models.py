import functools
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Posting:
    doc_id: int
    freq: int
    positions: tuple[
        int, ...
    ] = ()  # token positions in the document (only for indexes built with --positions)


@dataclass(frozen=True, slots=True)
class DocMeta:
    doc_id: int
    path: Path
    length: int  # number of tokens in the document


class Index(Mapping[str, list[Posting]]):
    def __init__(self, postings: dict[str, list[Posting]], doc_meta: dict[int, DocMeta]) -> None:
        # dict(...) rather than the defaultdict itself: reading a missing key from a
        # defaultdict silently CREATES an empty entry instead of KeyError and corrupts the index.
        self._postings = dict(postings)
        self._doc_meta = dict(doc_meta)

    # Mapping defines __eq__ by content, which would make the class unhashable,
    # but lru_cache needs hashable arguments. Compare by identity instead.
    def __eq__(self, other: object) -> bool:
        return self is other

    def __hash__(self) -> int:
        return object.__hash__(self)

    # container protocol

    def __len__(self) -> int:
        return len(self._postings)  # len(index) = number of terms

    def __contains__(self, term: object) -> bool:
        return term in self._postings  # "python" in index

    def __getitem__(self, term: str) -> list[Posting]:
        return self._postings[term]  # index["python"]; unknown term -> KeyError

    def __iter__(self) -> Iterator[str]:
        return iter(self._postings)  # for term in index

    def __repr__(self) -> str:
        return f"Index(terms={len(self):_}, docs={self.num_docs:_})"

    # computed attributes

    @property
    def num_docs(self) -> int:
        return len(self._doc_meta)

    @functools.cached_property
    def avg_doc_length(self) -> float:
        if not self._doc_meta:
            return 0.0
        return sum(m.length for m in self._doc_meta.values()) / self.num_docs

    @functools.cached_property
    def has_positions(self) -> bool:
        """Whether the index stores token positions (needed for phrase queries)."""
        for plist in self._postings.values():
            return bool(plist[0].positions)
        return False

    def doc_length(self, doc_id: int) -> int:
        return self._doc_meta[doc_id].length

    def df(self, term: str) -> int:
        """Document frequency: in how many documents the term occurs."""
        return len(self._postings.get(term, ()))

    def doc(self, doc_id: int) -> DocMeta:
        return self._doc_meta[doc_id]

    def docs(self) -> Iterator[DocMeta]:
        return iter(self._doc_meta.values())

    def doc_ids(self) -> set[int]:
        return set(self._doc_meta)

    def close(self) -> None:
        """Free memory. Called by open_index when leaving the with block."""
        self._postings = {}
        self._doc_meta = {}
        self.__dict__.pop("avg_doc_length", None)
        self.__dict__.pop("has_positions", None)
