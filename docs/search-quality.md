# Search quality

## Ranking

Scorers implement a `Protocol` with one method, `__call__(term, posting, index)`, so `search()` does not
depend on a concrete formula.

- **TF-IDF:** `(1 + log tf) · log(N / df)`
- **BM25:** `k1 = 1.5`, `b = 0.75`

Sanity checks that motivated BM25 as the default:

| tf | BM25 | TF-IDF |
|---:|---:|---:|
| 1 | 0.979 | 2.996 |
| 10 | 4.192 | 9.894 |
| 20 | 5.126 | 11.970 |
| 50 | 5.918 | 14.715 |

From 20 to 50 repetitions BM25 grows by 15% and saturates; TF-IDF grows by 23% and has no ceiling. BM25 also
normalizes by document length: one occurrence of the same word scores 0.922 in a 1 904-token story and 0.192
in a 327 831-token book.

## Query language

```
python AND (async OR await) NOT java "event loop"
```

- adjacent words mean implicit `AND`; precedence `NOT` > `AND` > `OR`; parentheses; `"phrases"` (need an
  index built with `--positions`);
- operators are recognized only in UPPERCASE, so `or` can still be searched as a word;
- syntax errors raise `QueryError` with a readable message (HTTP 400 in the API).

## Evaluation: precision@5

Hand-labelled relevance judgements for 10 keyword queries ([`eval/queries.json`](../eval/queries.json))
and 5 paraphrased queries whose words do not appear in the relevant texts
([`eval/queries_paraphrase.json`](../eval/queries_paraphrase.json)).

| Query set | BM25 (AND) | BM25 (OR) | Semantic | Hybrid (RRF) |
|---|---:|---:|---:|---:|
| keyword queries (10) | **0.44** | **0.44** | 0.42 | **0.44** |
| paraphrased queries (5) | 0.16 | 0.24 | **0.28** | 0.24 |

TF-IDF on keyword queries: 0.42.

- On keyword queries semantic search is not better than BM25.
- On paraphrases it wins: for *"women refuse to sleep with their husbands to end a conflict"* keyword search
  (AND) finds nothing, while semantic search ranks *Lysistrata* first.
- Hybrid fixes some semantic misses (*"medieval attempts to turn lead into gold"*: the alchemy book moves
  from #2 to #1), but its lexical part is an OR over all query words including stop words, so on average it
  is not better than pure semantic.
- Absolute values are low by construction: most queries have only 2 relevant books out of 5 slots
  (max P@5 = 0.40). There is no stemming, so `machines` does not match `machine`.

## Semantic search details

- Text is split into ~150-word chunks; `all-MiniLM-L6-v2` (ONNX via `fastembed`) produces 384-dim vectors.
- Vectors are L2-normalized, so cosine similarity is a single matrix product `E @ q`
  (9 092 chunks, 13.4 MB).
- A document's score is its best chunk's score.
- Hybrid = Reciprocal Rank Fusion of BM25 (OR) and semantic lists: `Σ 1 / (60 + rank)`.

## Reproduce

```bash
uv run python -m findex.evaluate index.bin eval/queries.json
uv run python -m benchmarks.search_quality index.bin embeddings.npz eval/queries.json eval/queries_paraphrase.json
```
