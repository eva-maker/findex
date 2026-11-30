"""Incremental, copy-on-write index updates: the result must equal a fresh build."""

from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from findex.live import SearchSnapshot, SourceDoc, apply_changes, build_snapshot
from findex.models import Index
from findex.store import FileStore, MemoryStore, StoredDoc
from findex.web.service import plain_snippet, run_search

type Content = tuple[dict[str, list[tuple[int, int, tuple[int, ...]]]], dict[int, int]]


def content(index: Index) -> Content:
    """Everything that matters for search, as plain data (Index compares by identity)."""
    postings = {t: [(p.doc_id, p.freq, p.positions) for p in index[t]] for t in sorted(index)}
    return postings, {m.doc_id: m.length for m in index.docs()}


WORDS = st.sampled_from(["cat", "dog", "sea", "old", "man", "chess", "gold", "war"])
TEXTS = st.lists(WORDS, min_size=1, max_size=12).map(" ".join)
# Distinct, non-contiguous ids, like rows that survived deletions in a database.
CORPORA = st.dictionaries(st.integers(1, 200), TEXTS, min_size=1, max_size=8)


def docs_of(corpus: dict[int, str]) -> list[SourceDoc]:
    return [SourceDoc(i, f"title {i}", text) for i, text in sorted(corpus.items())]


@settings(max_examples=60, deadline=None)
@given(corpus=CORPORA, data=st.data())
def test_removing_equals_building_without(corpus: dict[int, str], data: st.DataObject) -> None:
    gone = data.draw(st.sets(st.sampled_from(sorted(corpus))))
    full = build_snapshot(docs_of(corpus))
    removed = apply_changes(full, remove=gone, add=[])
    rest = build_snapshot(docs_of({i: t for i, t in corpus.items() if i not in gone}))
    assert content(removed.index) == content(rest.index)


@settings(max_examples=60, deadline=None)
@given(corpus=CORPORA)
def test_adding_one_by_one_equals_building_at_once(corpus: dict[int, str]) -> None:
    snapshot = build_snapshot([])
    for doc in reversed(docs_of(corpus)):  # out of id order on purpose
        snapshot = apply_changes(snapshot, remove=(), add=[doc])
    assert content(snapshot.index) == content(build_snapshot(docs_of(corpus)).index)
    for term in snapshot.index:
        ids = [p.doc_id for p in snapshot.index[term]]
        assert ids == sorted(ids)


@settings(max_examples=30, deadline=None)
@given(corpus=CORPORA, extra=TEXTS)
def test_update_does_not_change_the_old_snapshot(corpus: dict[int, str], extra: str) -> None:
    old = build_snapshot(docs_of(corpus))
    before = content(old.index)
    first = min(corpus)
    apply_changes(old, remove=[first], add=[SourceDoc(999, "new", extra)])
    assert content(old.index) == before
    assert isinstance(old.store, MemoryStore) and first in old.store


def test_replaying_changes_is_idempotent() -> None:
    docs = docs_of({1: "the cat", 2: "the dog"})
    once = apply_changes(build_snapshot(docs), remove=[2], add=[SourceDoc(3, "c", "a sea")])
    twice = apply_changes(once, remove=[2], add=[SourceDoc(3, "c", "a sea")])
    assert content(once.index) == content(twice.index)


def test_re_adding_an_id_replaces_the_document() -> None:
    snap = build_snapshot([SourceDoc(1, "old title", "cat")])
    snap = apply_changes(snap, remove=(), add=[SourceDoc(1, "new title", "dog")])
    assert "cat" not in snap.index and "dog" in snap.index
    assert snap.store.title(1) == "new title"


def test_search_uses_titles_and_texts_from_the_store() -> None:
    snap = build_snapshot(
        [SourceDoc(5, "Chess Machine", "A machine played chess."), SourceDoc(9, "Sea", "The sea.")]
    )
    page = run_search(snap.index, snap.store, "chess", 10, 1, "bm25")
    assert [(h.doc_id, h.title) for h in page.hits] == [(5, "Chess Machine")]
    assert plain_snippet(page.hits[0].snippet) == "A machine played chess."


def test_phrase_queries_work_on_database_snapshots() -> None:
    snap = build_snapshot([SourceDoc(1, "a", "old man"), SourceDoc(2, "b", "man old")])
    page = run_search(snap.index, snap.store, '"old man"', 10, 1, "bm25")
    assert [h.doc_id for h in page.hits] == [1]


def test_file_snapshots_are_read_only(tiny_index: Index) -> None:
    snap = SearchSnapshot(tiny_index, FileStore(tiny_index, Path(".")))
    with pytest.raises(TypeError):
        apply_changes(snap, remove=[0], add=[])


def test_memory_store_changes_return_a_new_store() -> None:
    store = MemoryStore()
    changed = store.changed(add={1: StoredDoc.build("t", "x")})
    assert len(store) == 0 and len(changed) == 1
    assert len(changed.changed(remove=[1, 2])) == 0
