"""
Retrieval algorithms: BM25, dense (MedCPT + FAISS), hybrid (RRF), and
cross-encoder reranking.

The search logic lives in `Retriever`, which works over any list of chunk
dictionaries plus a FAISS index whose vectors are in the same order as a
list of chunk IDs. That lets the chunking experiments
(`evaluation/chunk_experiment.py`) reuse exactly the same ranking code on
re-chunked corpora.

The module-level functions `bm25_search`, `dense_search`, `hybrid_search`
and `rerank_search` keep their old signatures and run against the default
production index. Models and indexes load lazily, on first use, and only
once per process.
"""

import json
import os
import sqlite3
from functools import lru_cache

# torch must be imported before faiss: on macOS both ship their own OpenMP
# runtime, and loading faiss's first makes torch segfault on CPU.
import torch  # noqa: F401
import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .generate_embeddings import encode, load_encoder, get_device


QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"

ARTICLE_MODEL = "ncbi/MedCPT-Article-Encoder"

RERANKER_MODEL = "BAAI/bge-reranker-base"

SEARCH_METHODS = ("bm25", "dense", "hybrid", "rerank")


# Cross-encoder batch size: small batches keep laptop memory in check, a
# GPU scores all 50 candidates in one pass.
RERANK_BATCH_SIZE = int(os.getenv("VET_RAG_RERANK_BATCH", "0")) or None


@lru_cache(maxsize=None)
def get_reranker(model_name=RERANKER_MODEL):

    from sentence_transformers import CrossEncoder

    device = get_device()

    reranker = CrossEncoder(model_name, device=str(device))

    # fp16 roughly halves cross-encoder latency on NVIDIA GPUs with no
    # meaningful change in ranking.
    if device.type == "cuda":
        reranker.model.half()

    return reranker


def rerank_batch_size():

    if RERANK_BATCH_SIZE:
        return RERANK_BATCH_SIZE

    return 64 if get_device().type in ("cuda", "xpu") else 8


def tokenize(text):

    return text.lower().split()


def parse_tags(value):
    """Species/breed/condition tags are stored as JSON lists."""

    if not value:
        return []

    if isinstance(value, list):
        return value

    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return []

    return parsed if isinstance(parsed, list) else []


def load_documents(db_path):

    conn = sqlite3.connect(db_path)

    conn.row_factory = sqlite3.Row

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                c.chunk_id,
                c.pmcid,
                c.version,
                c.section,
                c.chunk_index,
                c.chunk_text,
                c.species,
                c.breeds,
                c.conditions,
                c.word_count,

                a.title,
                a.journal,
                a.publication_date,
                a.article_type,
                a.doi,
                a.source_url

            FROM chunks c

            LEFT JOIN articles a
                ON c.pmcid = a.pmcid
                AND c.version = a.version

            ORDER BY c.chunk_id
        """)

        return [dict(row) for row in cursor.fetchall()]

    finally:

        conn.close()


class Retriever:
    """
    Search over one chunked corpus.

    Args:
        chunks: list of dicts, each with at least `chunk_id` and
            `chunk_text` (plus any metadata to pass through to results).
        index: FAISS index over the chunk embeddings (inner product on
            L2-normalized vectors).
        index_chunk_ids: chunk IDs in the same order as the index vectors.
    """

    def __init__(self, chunks, index, index_chunk_ids):

        if len(index_chunk_ids) != index.ntotal:
            raise ValueError(
                "FAISS index and chunk ID list have different "
                "numbers of entries. Rebuild both together."
            )

        self.chunk_ids = [chunk["chunk_id"] for chunk in chunks]

        # The index must have been built from this corpus. If the IDs do
        # not line up, dense/hybrid/rerank silently return nothing useful.
        known = set(self.chunk_ids)
        matched = sum(int(i) in known for i in index_chunk_ids)

        if len(index_chunk_ids) and matched / len(index_chunk_ids) < 0.95:
            raise ValueError(
                f"Only {matched:,} of {len(index_chunk_ids):,} FAISS index "
                f"entries match a chunk in the database ({len(known):,} "
                "chunks). The index was built from a different database: "
                "rebuild it with `python -m retrieval.build_faiss_index "
                "--db-path <db>` or point VET_RAG_INDEX / "
                "VET_RAG_CHUNK_IDS at the matching files."
            )

        self.chunk_metadata = {
            chunk["chunk_id"]: chunk
            for chunk in chunks
        }

        self.index = index

        self.index_chunk_ids = np.asarray(index_chunk_ids)

        self.bm25 = BM25Okapi([
            tokenize(chunk["chunk_text"] or "")
            for chunk in chunks
        ])

    # --------------------------------------------------------
    # Individual retrievers
    # --------------------------------------------------------

    def bm25_search(self, query, top_k=10):

        scores = self.bm25.get_scores(tokenize(query))

        indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for i in indices:

            score = float(scores[i])

            if score <= 0:
                continue

            results.append({
                **self.chunk_metadata[self.chunk_ids[i]],
                "score": score
            })

        return results

    def embed_query(self, query):

        tokenizer, model = load_encoder(QUERY_MODEL)

        query_embedding = np.asarray(
            encode([query], tokenizer, model, max_length=64),
            dtype="float32"
        )

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        if query_embedding.shape[1] != self.index.d:
            raise ValueError(
                f"Embedding dimension {query_embedding.shape[1]} "
                f"does not match FAISS dimension {self.index.d}."
            )

        return query_embedding

    def dense_search(self, query, top_k=10, query_embedding=None):

        if query_embedding is None:
            query_embedding = self.embed_query(query)

        search_k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(query_embedding, search_k)

        results = []

        for score, position in zip(scores[0], indices[0]):

            if position == -1:
                continue

            metadata = self.chunk_metadata.get(
                self.index_chunk_ids[position].item()
            )

            if metadata is None:
                continue

            results.append({
                **metadata,
                "score": float(score)
            })

        return results

    def hybrid_search(
        self,
        query,
        top_k=10,
        candidate_k=50,
        rrf_k=60,
        query_embedding=None
    ):

        bm25_results = self.bm25_search(query, top_k=candidate_k)

        dense_results = self.dense_search(
            query,
            top_k=candidate_k,
            query_embedding=query_embedding
        )

        # Reciprocal rank fusion: sum 1 / (rrf_k + rank) per method.

        fused_scores = {}

        for ranking in (bm25_results, dense_results):

            for rank, result in enumerate(ranking, start=1):

                chunk_id = result["chunk_id"]

                fused_scores[chunk_id] = (
                    fused_scores.get(chunk_id, 0.0)
                    + 1.0 / (rrf_k + rank)
                )

        fused_results = sorted(
            [
                {
                    **self.chunk_metadata[chunk_id],
                    "rrf_score": score
                }
                for chunk_id, score in fused_scores.items()
                if chunk_id in self.chunk_metadata
            ],
            key=lambda x: x["rrf_score"],
            reverse=True
        )

        return fused_results[:top_k]

    def rerank_search(
        self,
        query,
        top_k=10,
        candidate_k=50,
        query_embedding=None
    ):

        candidates = self.hybrid_search(
            query,
            top_k=candidate_k,
            candidate_k=candidate_k,
            query_embedding=query_embedding
        )

        if not candidates:
            return []

        pairs = [
            (
                query,
                (
                    f"Title: {candidate.get('title') or ''}\n"
                    f"Section: {candidate.get('section') or ''}\n"
                    f"Species: {candidate.get('species') or ''}\n"
                    f"{candidate['chunk_text']}"
                )
            )
            for candidate in candidates
        ]

        scores = get_reranker().predict(
            pairs,
            batch_size=rerank_batch_size(),
            show_progress_bar=False
        )

        results = [
            {**candidate, "reranker_score": float(score)}
            for candidate, score in zip(candidates, scores)
        ]

        results.sort(key=lambda x: x["reranker_score"], reverse=True)

        return results[:top_k]

    # --------------------------------------------------------
    # Single entry point
    # --------------------------------------------------------

    def search(
        self,
        query,
        method="rerank",
        top_k=10,
        candidate_k=50,
        species=None,
        query_embedding=None
    ):
        """
        Run one retrieval method. With `species`, keep only chunks whose
        species tags include it (over-fetching so top_k can still fill).
        """

        fetch_k = top_k if not species else max(top_k * 5, candidate_k)

        if method == "bm25":
            results = self.bm25_search(query, top_k=fetch_k)
        elif method == "dense":
            results = self.dense_search(
                query, top_k=fetch_k, query_embedding=query_embedding
            )
        elif method == "hybrid":
            results = self.hybrid_search(
                query,
                top_k=fetch_k,
                candidate_k=max(candidate_k, fetch_k),
                query_embedding=query_embedding
            )
        elif method == "rerank":
            results = self.rerank_search(
                query,
                top_k=fetch_k,
                candidate_k=max(candidate_k, fetch_k),
                query_embedding=query_embedding
            )
        else:
            raise ValueError(
                f"Unknown method {method!r}; expected one of {SEARCH_METHODS}"
            )

        if species:
            results = [
                result for result in results
                if species in parse_tags(result.get("species"))
            ]

        return results[:top_k]


@lru_cache(maxsize=None)
def get_default_retriever(
    db_path,
    index_path,
    chunk_ids_path
):
    """Load the production corpus and FAISS index once per process."""

    return Retriever(
        chunks=load_documents(db_path),
        index=faiss.read_index(index_path),
        index_chunk_ids=np.load(chunk_ids_path)
    )


# ============================================================
# Backward-compatible module-level API
# ============================================================

def bm25_search(db_path, index_path, chunk_ids_path, query, top_k=10):
    return get_default_retriever(db_path, index_path, chunk_ids_path).bm25_search(query, top_k=top_k)


def dense_search(db_path, index_path, chunk_ids_path, query, top_k=10):

    return get_default_retriever(db_path, index_path, chunk_ids_path).dense_search(query, top_k=top_k)


def hybrid_search(db_path, index_path, chunk_ids_path, query, top_k=10, candidate_k=50, rrf_k=60):

    return get_default_retriever(db_path, index_path, chunk_ids_path).hybrid_search(
        query, top_k=top_k, candidate_k=candidate_k, rrf_k=rrf_k
    )


def rerank_search(db_path, index_path, chunk_ids_path, query, top_k=10, candidate_k=50):

    return get_default_retriever(db_path, index_path, chunk_ids_path).rerank_search(
        query, top_k=top_k, candidate_k=candidate_k
    )

