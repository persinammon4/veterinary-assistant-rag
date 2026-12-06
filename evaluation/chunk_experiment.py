"""
Chunking experiment: how do chunk size, chunk overlap and the article
encoder's token limit change retrieval quality on the veterinary question
set?

For every (chunk_size, overlap) in the grid the corpus is re-chunked from
the database, embedded with MedCPT (cached under data/experiments/), put
in an exact FAISS index (IndexFlatIP, so HNSW approximation does not
blur the comparison) and searched with each retrieval method.

Usage (from the repository root):

    python -m evaluation.chunk_experiment
    python -m evaluation.chunk_experiment --grid 128:16,256:32,512:50 \\
        --embed-max-tokens 64,512 --methods bm25,dense,hybrid
    python -m evaluation.chunk_experiment --max-articles 40   # smoke test

Writes, under --out (default evaluation/results/):
    chunk_experiment_<timestamp>.csv            one row per config/method
    chunk_experiment_<timestamp>_questions.csv  one row per question
and prints a summary table.
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

# torch must be imported before faiss: on macOS both ship their own OpenMP
# runtime, and loading faiss's first makes torch segfault on CPU.
import torch  # noqa: F401
import faiss
import numpy as np
import pandas as pd
from tqdm import tqdm

from evaluation.corpus import corpus_fingerprint, load_sections, rechunk
from evaluation.metrics import (
    DEFAULT_QUESTIONS,
    auroc,
    is_answerable,
    load_questions,
    question_metrics,
    top_score,
)
from retrieval.generate_embeddings import encode, load_encoder
from retrieval.retrieval_algorithms import (
    ARTICLE_MODEL,
    QUERY_MODEL,
    SEARCH_METHODS,
    Retriever,
)


def parse_grid(text):

    grid = []

    for item in text.split(","):
        size, overlap = (int(part) for part in item.split(":"))
        if overlap >= size:
            raise ValueError(f"overlap must be < chunk size in {item!r}")
        grid.append((size, overlap))

    return grid


def restrict_articles(sections, questions, max_articles):
    """Keep every gold article plus the first `max_articles` others."""

    gold = {
        pmcid
        for question in questions
        for pmcid in question["gold_pmcids"]
    }

    others = sorted({s["pmcid"] for s in sections} - gold)[:max_articles]

    keep = gold | set(others)

    return [section for section in sections if section["pmcid"] in keep]


def embed_chunks(chunks, max_tokens, cache_dir, batch_size):
    """Embed chunk texts with the article encoder, caching to disk."""

    cache_path = Path(cache_dir) / (
        f"{ARTICLE_MODEL.replace('/', '_')}_{corpus_fingerprint(chunks)}"
        f"_tok{max_tokens}.npy"
    )

    if cache_path.exists():
        embeddings = np.load(cache_path)
        if len(embeddings) == len(chunks):
            return embeddings, 0.0

    tokenizer, model = load_encoder(ARTICLE_MODEL)

    texts = [chunk["chunk_text"] for chunk in chunks]

    started = time.perf_counter()

    parts = []

    for start in tqdm(
        range(0, len(texts), 512),
        desc=f"Embedding {len(texts)} chunks (max {max_tokens} tokens)",
        leave=False
    ):
        parts.append(encode(
            texts[start:start + 512],
            tokenizer,
            model,
            max_length=max_tokens,
            batch_size=batch_size
        ))

    embeddings = np.concatenate(parts).astype(np.float32)

    seconds = time.perf_counter() - started

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, embeddings)

    return embeddings, seconds


def truncated_fraction(chunks, max_tokens):
    """Share of chunks longer than the encoder's token limit."""

    tokenizer, _ = load_encoder(ARTICLE_MODEL)

    lengths = [
        len(ids)
        for ids in tokenizer(
            [chunk["chunk_text"] for chunk in chunks],
            add_special_tokens=True,
            truncation=False
        )["input_ids"]
    ]

    return float(np.mean([length > max_tokens for length in lengths]))


def evaluate(retriever, questions, method, query_embeddings, top_k,
             budget_words):
    """Run one method over every question; return per-question rows."""

    rows = []

    for question in questions:

        started = time.perf_counter()

        results = retriever.search(
            question["question"],
            method=method,
            # Fetch extra so the context-budget metric has room.
            top_k=max(top_k, 50),
            query_embedding=query_embeddings[question["id"]]
        )

        latency_ms = (time.perf_counter() - started) * 1000

        row = {
            "question_id": question["id"],
            "category": question["category"],
            "answerable": is_answerable(question),
            "top_score": top_score(results, method),
            "latency_ms": latency_ms,
        }

        if row["answerable"]:
            row.update(question_metrics(
                results,
                question,
                ks=tuple(k for k in (1, 3, 5, 10) if k <= top_k),
                budget_words=budget_words
            ))

        rows.append(row)

    return rows


def summarize(rows):

    frame = pd.DataFrame(rows)

    answerable = frame[frame["answerable"]]

    metric_columns = [
        column for column in answerable.columns
        if column.startswith(("hit@", "mrr", "recall", "ndcg",
                              "context_words"))
    ]

    summary = answerable[metric_columns].mean().to_dict()

    summary["latency_ms"] = frame["latency_ms"].median()

    summary["abstain_auroc"] = auroc(
        frame.loc[frame["answerable"], "top_score"].tolist(),
        frame.loc[
            (~frame["answerable"]) & (frame["category"] != "ambiguous"),
            "top_score"
        ].tolist()
    )

    return summary


def main():

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--grid", default="128:16,256:32,384:48,512:50",
                        help="chunk_size:overlap pairs, in words")
    parser.add_argument("--embed-max-tokens", default="512",
                        help="comma-separated encoder token limits, "
                             "e.g. 64,512")
    parser.add_argument("--methods", default="bm25,dense,hybrid,rerank")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--budget-words", type=int, default=2000,
                        help="context budget for the hit@budget metric")
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("--out", default="evaluation/results")
    parser.add_argument("--cache-dir", default="data/experiments")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-articles", type=int, default=None,
                        help="smoke test: keep gold articles plus this "
                             "many others")
    args = parser.parse_args()

    grid = parse_grid(args.grid)
    token_limits = [int(t) for t in args.embed_max_tokens.split(",")]
    methods = args.methods.split(",")

    unknown = set(methods) - set(SEARCH_METHODS)
    if unknown:
        parser.error(f"unknown methods: {sorted(unknown)}")

    questions = load_questions(args.questions)

    sections = load_sections()

    if args.max_articles is not None:
        sections = restrict_articles(sections, questions, args.max_articles)

    print(f"{len(questions)} questions, {len(sections)} sections from "
          f"{len({s['pmcid'] for s in sections})} articles")

    # Query embeddings do not depend on chunking: compute them once.
    query_tokenizer, query_model = load_encoder(QUERY_MODEL)

    query_vectors = encode(
        [q["question"] for q in questions],
        query_tokenizer,
        query_model,
        max_length=64
    ).astype(np.float32)

    query_embeddings = {
        question["id"]: query_vectors[i:i + 1]
        for i, question in enumerate(questions)
    }

    summary_rows = []
    question_rows = []

    for chunk_size, overlap in grid:

        chunks = rechunk(sections, chunk_size, overlap)

        words = [chunk["token_count"] for chunk in chunks]

        config = {
            "chunk_size": chunk_size,
            "overlap": overlap,
            "n_chunks": len(chunks),
            "mean_chunk_words": float(np.mean(words)),
        }

        print(f"\n=== chunk_size={chunk_size} overlap={overlap}: "
              f"{len(chunks)} chunks")

        for limit_index, max_tokens in enumerate(token_limits):

            embeddings, embed_seconds = embed_chunks(
                chunks, max_tokens, args.cache_dir, args.batch_size
            )

            truncated = truncated_fraction(chunks, max_tokens)

            faiss.normalize_L2(embeddings)
            index = faiss.IndexFlatIP(embeddings.shape[1])
            index.add(embeddings)

            retriever = Retriever(
                chunks, index, [chunk["chunk_id"] for chunk in chunks]
            )

            for method in methods:

                # BM25 ignores the encoder: run it once per chunk config.
                if method == "bm25" and limit_index > 0:
                    continue

                rows = evaluate(
                    retriever, questions, method, query_embeddings,
                    args.top_k, args.budget_words
                )

                run = {
                    **config,
                    "embed_max_tokens": (
                        None if method == "bm25" else max_tokens
                    ),
                    "truncated_frac": (
                        None if method == "bm25" else truncated
                    ),
                    "embed_seconds": (
                        None if method == "bm25" else embed_seconds
                    ),
                    "method": method,
                }

                summary_rows.append({**run, **summarize(rows)})

                question_rows.extend({**run, **row} for row in rows)

                latest = summary_rows[-1]
                print(f"  {method:<7} tok={max_tokens:<4} "
                      f"hit@5={latest.get('hit@5', float('nan')):.3f} "
                      f"mrr={latest['mrr']:.3f} "
                      f"auroc={latest['abstain_auroc']:.3f} "
                      f"{latest['latency_ms']:.0f} ms")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    summary = pd.DataFrame(summary_rows)
    summary_path = out_dir / f"chunk_experiment_{stamp}.csv"
    summary.to_csv(summary_path, index=False)

    pd.DataFrame(question_rows).to_csv(
        out_dir / f"chunk_experiment_{stamp}_questions.csv", index=False
    )

    columns = [c for c in (
        "chunk_size", "overlap", "embed_max_tokens", "method", "n_chunks",
        "hit@1", "hit@5", "hit@10", "mrr", "recall", "ndcg", "hit@budget",
        "context_words", "abstain_auroc", "latency_ms"
    ) if c in summary.columns]

    print("\n" + summary[columns].round(3).to_string(index=False))
    print(f"\nSaved {summary_path}")


if __name__ == "__main__":
    main()
