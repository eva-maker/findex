"""Updating a search index while it is being served.

Search always works on an immutable ``SearchSnapshot`` (index + document store). An update builds a new
snapshot and the caller swaps a single reference, so a request that is already running never sees a
half-updated index. Updates are incremental and copy-on-write: only the changed documents are tokenized,
and only the posting lists of their terms are copied; everything else is shared with the old snapshot.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from heapq import merge as merge_sorted
from pathlib import Path

from findex.corpus import Document
from findex.index import partial_from_documents
from findex.models import DocMeta, Index, Posting
from findex.store import DocumentStore, MemoryStore, StoredDoc
from findex.vectorized import vectors_for


@dataclass(frozen=True, slots=True)
class SearchSnapshot:
    index: Index
    store: DocumentStore


@dataclass(frozen=True, slots=True)
class SourceDoc:
    """A document as it comes from the database."""

    doc_id: int
    title: str
    text: str


def _doc_path(doc_id: int) -> Path:
    # The index keeps a path per document; database documents get a synthetic one.
    # User-facing titles always come from the store, never from this path.
    return Path(f"db/{doc_id}")


def remove_documents(index: Index, doc_ids: Iterable[int]) -> Index:
    """A new index without ``doc_ids``. Unknown ids are ignored, so replaying a removal is harmless."""
    gone = set(doc_ids) & index.doc_ids()
    if not gone:
        return index
    postings: dict[str, list[Posting]] = {}
    for term in index:
        plist = index[term]
        if any(p.doc_id in gone for p in plist):
            kept = [p for p in plist if p.doc_id not in gone]
            if kept:
                postings[term] = kept
        else:
            postings[term] = plist  # shared with the old index, never mutated
    doc_meta = {m.doc_id: m for m in index.docs() if m.doc_id not in gone}
    return Index(postings, doc_meta)


def add_documents(index: Index, docs: Sequence[SourceDoc], positions: bool) -> Index:
    """A new index with ``docs`` added. Documents whose id is already indexed are skipped,
    so replaying an addition is harmless."""
    present = index.doc_ids()
    fresh = [d for d in docs if d.doc_id not in present]
    if not fresh:
        return index
    postings: dict[str, list[Posting]] = {term: index[term] for term in index}
    doc_meta: dict[int, DocMeta] = {m.doc_id: m for m in index.docs()}
    for doc in fresh:
        # One document per partial, so it gets exactly its own database id.
        part = partial_from_documents(
            [Document(_doc_path(doc.doc_id), doc.text)], doc.doc_id, positions
        )
        doc_meta.update(part.doc_meta)
        for term, new in part.postings.items():
            old = postings.get(term)
            # Posting lists must stay sorted by doc_id; a new list is built, the old one is untouched.
            postings[term] = new if old is None else list(merge_sorted(old, new, key=_by_doc))
    return Index(postings, doc_meta)


def _by_doc(posting: Posting) -> int:
    return posting.doc_id


def build_snapshot(docs: Sequence[SourceDoc], positions: bool = True) -> SearchSnapshot:
    return apply_changes(
        SearchSnapshot(Index({}, {}), MemoryStore()), remove=(), add=docs, positions=positions
    )


def apply_changes(
    snapshot: SearchSnapshot,
    remove: Iterable[int],
    add: Sequence[SourceDoc],
    positions: bool = True,
) -> SearchSnapshot:
    """Remove, then add. Re-adding a removed id replaces the document. CPU-bound: run it off the
    event loop."""
    store = snapshot.store
    if not isinstance(store, MemoryStore):
        raise TypeError("only a database-backed snapshot can be updated")
    removed = set(remove) | {d.doc_id for d in add}
    index = add_documents(remove_documents(snapshot.index, removed), add, positions)
    new_docs: Mapping[int, StoredDoc] = {d.doc_id: StoredDoc.build(d.title, d.text) for d in add}
    new_store = store.changed(remove=removed, add=new_docs)
    vectors_for(index)  # build the NumPy scorer arrays now, not on the first search
    return SearchSnapshot(index, new_store)
