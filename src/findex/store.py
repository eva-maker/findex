"""Where search gets document titles and texts from.

The inverted index knows only ids, term frequencies and lengths. Snippets, titles and the document view
need the documents themselves; a ``DocumentStore`` hides whether they come from ``.txt`` files on disk or
from rows loaded out of the database.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from findex.corpus import read_document
from findex.models import Index
from findex.snippets import DocTokens, build_doc_tokens, load_doc_tokens


class DocumentStore(Protocol):
    def title(self, doc_id: int) -> str: ...

    def text(self, doc_id: int) -> str: ...

    def tokens(self, doc_id: int) -> DocTokens:
        """Tokenized text for snippets."""
        ...


class FileStore:
    """Documents are ``.txt`` files; the index stores their paths."""

    def __init__(self, index: Index, corpus_dir: Path | None) -> None:
        self.index = index
        self.corpus_dir = corpus_dir

    def path(self, doc_id: int) -> Path:
        path = self.index.doc(doc_id).path
        return self.corpus_dir / path.name if self.corpus_dir is not None else path

    def title(self, doc_id: int) -> str:
        return self.index.doc(doc_id).path.stem

    def text(self, doc_id: int) -> str:
        return read_document(self.path(doc_id))

    def tokens(self, doc_id: int) -> DocTokens:
        return load_doc_tokens(self.path(doc_id))  # cached per path

    def warm(self) -> int:
        """Tokenize every document up front, so the first search does not pay for it."""
        loaded = 0
        for meta in self.index.docs():
            try:
                self.tokens(meta.doc_id)
            except OSError:
                continue
            loaded += 1
        return loaded


@dataclass(frozen=True, slots=True)
class StoredDoc:
    title: str
    text: str
    tokens: DocTokens

    @classmethod
    def build(cls, title: str, text: str) -> StoredDoc:
        return cls(title, text, build_doc_tokens(text))


class MemoryStore:
    """Documents held in memory (loaded from the database). Immutable: changes return a new store,
    so a search that already holds this store keeps a consistent view."""

    def __init__(self, docs: Mapping[int, StoredDoc] | None = None) -> None:
        self._docs: dict[int, StoredDoc] = dict(docs or {})

    def __len__(self) -> int:
        return len(self._docs)

    def __contains__(self, doc_id: object) -> bool:
        return doc_id in self._docs

    def title(self, doc_id: int) -> str:
        return self._docs[doc_id].title

    def text(self, doc_id: int) -> str:
        return self._docs[doc_id].text

    def tokens(self, doc_id: int) -> DocTokens:
        return self._docs[doc_id].tokens

    def changed(
        self, remove: Iterable[int] = (), add: Mapping[int, StoredDoc] | None = None
    ) -> MemoryStore:
        docs = dict(self._docs)
        for doc_id in remove:
            docs.pop(doc_id, None)
        docs.update(add or {})
        return MemoryStore(docs)
