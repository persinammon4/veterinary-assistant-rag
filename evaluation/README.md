# Evaluation

Run every command from the repository root.

## Test set: `vet_questions.jsonl`

58 questions, one JSON object per line:

| field | meaning |
|---|---|
| `id` | `q001` … |
| `category` | `clinical_vignette` (case description), `literature` (evidence question), `out_of_corpus` (no article in the corpus covers it), `off_topic`, `ambiguous` |
| `species` | target species |
| `expected_behavior` | `answer`, `abstain`, or `either` (not scored) |
| `gold_pmcids` | articles that answer the question; relevance is judged per article, so the labels survive re-chunking |
| `expected_diagnoses` | terms that a correct differential list should mention (case-insensitive substring match) |

Breakdown: 50 answerable (35 clinical vignettes and 15 literature questions over dogs, cats,
cattle, horses, pigs and poultry), 7 that should abstain (lily toxicity, GDV, rabbit GI
stasis, metabolic bone disease, chocolate toxicity, cruciate rupture and a training
question, none of which the 500-article corpus covers), and the original Cavalier test
query, marked `ambiguous`.

The questions paraphrase each case or study instead of quoting the title, so that
BM25 cannot win on exact phrasing. To add a question, append a line and check that
each gold PMCID exists in `articles`.

## Chunking experiment

```bash
python -m evaluation.chunk_experiment                                   # default grid
python -m evaluation.chunk_experiment --grid 128:16,256:32,512:50 --embed-max-tokens 64,512
python -m evaluation.chunk_experiment --methods bm25,dense,hybrid       # skip the slow reranker
python -m evaluation.chunk_experiment --max-articles 40                 # quick smoke test
```

Section text is rebuilt from the `chunks` table (lossless, because ingestion used 50-word
overlap) and re-chunked with the same `chunk_text` function used at ingestion. Each
configuration is embedded with MedCPT once and cached under `data/experiments/`, so
reruns only pay for search. Dense search uses an exact `IndexFlatIP` index here.

Variables:

- `chunk_size:overlap` in words
- `--embed-max-tokens`: the article encoder's token limit. 512 words is roughly 700
  WordPiece tokens, so 512-word chunks are truncated even at 512 tokens; `truncated_frac`
  reports the share. Passing `64` reproduces the old `build_faiss_index.py` behaviour.

Metrics, averaged over the answerable questions (relevant = chunk from a gold article):

- `hit@k`: a gold chunk is in the top k
- `mrr`: mean reciprocal rank of the first gold chunk (within the top 10)
- `recall`: share of gold articles in the top 10 (matters for multi-article questions)
- `ndcg`: over distinct articles in the top 10
- `hit@budget`: hit within the leading chunks that fit in `--budget-words` (default 2000). This
  is the fairest comparison across chunk sizes, because 10 small chunks hold far less
  text than 10 large ones.
- `context_words`: words in the top 10 chunks, a proxy for prompt length
- `abstain_auroc`: how well the top retrieval score separates answerable from
  out-of-corpus questions. A value near 1 means a score threshold could trigger
  abstention before the LLM is called.
- `latency_ms`: median search time per query

Results go to `evaluation/results/` and appear in the app's **Experiments** tab.

## End-to-end evaluation

```bash
python -m evaluation.evaluate_rag                                   # retrieval only, all methods
python -m evaluation.evaluate_rag --methods rerank --generate       # + LLM via Ollama
python -m evaluation.evaluate_rag --methods rerank --generate --ids q001,q051
```

This uses the production index. With `--generate` it also reports `abstention_acc`,
`cites_gold` and `diagnosis_match` (see the module docstring), and saves raw LLM
output to `_generations.jsonl`.
