import functools
import heapq
import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from operator import itemgetter
from typing import Final, Literal, Protocol

from findex.models import Index, Posting
from findex.query import parse
from findex.timing import timed

log = logging.getLogger(__name__)

ScorerName = Literal["bm25", "tfidf"]


class Scorer(Protocol):
    def __call__(self, term: str, posting: Posting, index: Index, /) -> float: ...


@dataclass(frozen=True)
class TfIdf:
    """weight = (1 + log tf) * log(N / df)"""

    def __call__(self, term: str, posting: Posting, index: Index) -> float:
        idf = math.log(index.num_docs / index.df(term))
        tf = 1 + math.log(posting.freq)
        return tf * idf


@dataclass(frozen=True)
class BM25:
    """TF-IDF with TF saturation (k1) and document length normalization (b)."""

    k1: float = 1.5
    b: float = 0.75

    def __call__(self, term: str, posting: Posting, index: Index) -> float:
        n = index.num_docs
        df = index.df(term)
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))

        doc_len = index.doc_length(posting.doc_id)
        length_norm = 1 - self.b + self.b * doc_len / index.avg_doc_length

        tf = posting.freq
        return idf * tf * (self.k1 + 1) / (tf + self.k1 * length_norm)


DEFAULT_SCORER: Final[Scorer] = BM25()


@dataclass(frozen=True, order=True)
class SearchResult:
    # order=True compares fields top to bottom, so score comes first:
    # then sorted(results) / max(results) order by relevance.
    score: float
    doc_id: int
    title: str

    def __str__(self) -> str:
        return f"{self.score:7.3f}  [{self.doc_id}] {self.title}"


@functools.lru_cache(maxsize=256)
def matching_ids(index: Index, query: str) -> tuple[tuple[str, ...], frozenset[int]]:
    """The boolean part of search, cached. Returns immutable tuple/frozenset:
    the cache hands the same object to every caller, so it must not be mutable."""
    tree = parse(query)
    return tuple(tree.positive_terms()), frozenset(tree.evaluate(index))


@timed
def search(
    index: Index,
    query: str,
    scorer: Scorer = DEFAULT_SCORER,
    k: int = 10,
) -> list[SearchResult]:
    """First the query language decides which documents MATCH (boolean),
    then the scorer orders them by relevance."""
    hits_before = matching_ids.cache_info().hits
    terms, matched = matching_ids(index, query)
    cache_hit = matching_ids.cache_info().hits > hits_before
    log.debug("query %r: cache %s", query, "HIT" if cache_hit else "miss")

    scores: defaultdict[int, float] = defaultdict(float)
    for term in set(terms):  # terms under NOT do not score
        for posting in index.get(term, ()):
            if posting.doc_id in matched:
                scores[posting.doc_id] += scorer(term, posting, index)

    # top-k without a full sort: O(n log k)
    top = heapq.nlargest(k, scores.items(), key=itemgetter(1))
    return [SearchResult(score, doc_id, index.doc(doc_id).path.stem) for doc_id, score in top]


def make_scorer(name: ScorerName) -> Scorer:
    """CLI string -> scorer object. The Literal type rejects unknown names."""
    if name == "bm25":
        return BM25()
    return TfIdf()
