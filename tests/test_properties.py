"""Properties (Hypothesis): not single examples but claims "for any input".

When Hypothesis finds a counterexample, it shrinks it to the smallest one,
so the failure message is short and clear.
"""

import tempfile
from pathlib import Path

from hypothesis import example, given, settings
from hypothesis import strategies as st

from findex.corpus import Document
from findex.index import index_documents
from findex.models import DocMeta, Index, Posting
from findex.search import merge_and, merge_not, merge_or, set_and, set_not, set_or
from findex.serialize import load_index, save_index
from findex.tokens import tokenize

# No surrogates (Cs): they are half-characters that cannot be encoded in UTF-8.
text_strategy = st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=200)

# a sorted list of unique doc_ids, like real postings
sorted_ids = st.lists(st.integers(min_value=0, max_value=200), unique=True).map(sorted)


@st.composite
def indexes(draw: st.DrawFn) -> Index:
    """A random but valid Index: sorted postings, lengths > 0."""
    num_docs = draw(st.integers(min_value=1, max_value=5))
    with_positions = draw(st.booleans())
    terms = draw(
        st.lists(
            st.text(alphabet=st.characters(blacklist_categories=("Cs",)), min_size=1, max_size=8),
            max_size=8,
            unique=True,
        )
    )
    postings: dict[str, list[Posting]] = {}
    for term in terms:
        doc_ids = draw(
            st.lists(st.integers(0, num_docs - 1), min_size=1, max_size=num_docs, unique=True)
        )
        plist: list[Posting] = []
        for doc_id in sorted(doc_ids):
            freq = draw(st.integers(min_value=1, max_value=5))
            positions = tuple(range(freq)) if with_positions else ()
            plist.append(Posting(doc_id, freq, positions))
        postings[term] = plist
    doc_meta = {
        d: DocMeta(d, Path(f"doc{d}.txt"), draw(st.integers(min_value=1, max_value=1000)))
        for d in range(num_docs)
    }
    return Index(postings, doc_meta)


def snapshot(index: Index) -> tuple[dict[str, list[Posting]], list[DocMeta]]:
    return {t: list(pl) for t, pl in index.items()}, list(index.docs())


@settings(max_examples=50, deadline=None)
@given(index=indexes(), fmt=st.sampled_from([".bin", ".json"]))
def test_property_save_load_roundtrip(index: Index, fmt: str) -> None:
    """load(save(index)) contains exactly what index does (both formats)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"ix{fmt}"
        save_index(index, path)
        assert snapshot(load_index(path)) == snapshot(index)


@settings(max_examples=100)
@given(texts=st.lists(text_strategy, max_size=6))
def test_property_postings_are_always_sorted(texts: list[str]) -> None:
    """For any documents, posting lists are sorted by doc_id without duplicates."""
    docs = [Document(Path(f"{i}.txt"), text) for i, text in enumerate(texts)]
    index = index_documents(docs)
    for plist in index.values():
        ids = [p.doc_id for p in plist]
        assert ids == sorted(set(ids))
        assert all(p.freq >= 1 for p in plist)


@given(a=sorted_ids, b=sorted_ids)
def test_property_merge_matches_set_operations(a: list[int], b: list[int]) -> None:
    """Oracle: the fast merge agrees with the obviously correct set version."""
    assert merge_and(a, b) == sorted(set(a) & set(b)) == set_and(a, b)
    assert merge_or(a, b) == sorted(set(a) | set(b)) == set_or(a, b)
    assert merge_not(a, b) == sorted(set(a) - set(b)) == set_not(a, b)


@given(text=text_strategy)
def test_property_tokens_are_never_empty(text: str) -> None:
    assert all(token != "" for token in tokenize(text))


@example("İ")  # a real counterexample that Hypothesis might not find quickly by itself
@given(text=text_strategy)
def test_property_tokenize_is_idempotent(text: str) -> None:
    """Tokenizing already tokenized text changes nothing."""
    once = list(tokenize(text))
    assert list(tokenize(" ".join(once))) == once
