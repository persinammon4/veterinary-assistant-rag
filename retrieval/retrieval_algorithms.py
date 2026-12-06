
import sqlite3
import torch
import numpy as np
import faiss

from transformers import AutoTokenizer, AutoModel
from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi

from .generate_embeddings import encode


DATABASE_URL = "data/veterinary_pmc.db"

FAISS_INDEX_PATH = "data/indexes/veterinary_hnsw.index" # unimplemented

CHUNK_IDS_PATH = "data/indexes/chunk_ids.npy"

QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"

ARTICLE_MODEL = "ncbi/MedCPT-Article-Encoder"

RERANKER_MODEL = "BAAI/bge-reranker-base"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


query_tokenizer = AutoTokenizer.from_pretrained(
    QUERY_MODEL
)

query_model = AutoModel.from_pretrained(
    QUERY_MODEL
).to(DEVICE)

query_model.eval()


article_tokenizer = AutoTokenizer.from_pretrained(
    ARTICLE_MODEL
)

article_model = AutoModel.from_pretrained(
    ARTICLE_MODEL
).to(DEVICE)

article_model.eval()


reranker = CrossEncoder(
    RERANKER_MODEL,
    device=DEVICE
)


index = faiss.read_index(
    FAISS_INDEX_PATH
)

# These IDs must be in exactly the same order
# as the vectors in the FAISS index.

faiss_chunk_ids = np.load(
    CHUNK_IDS_PATH
)

if len(faiss_chunk_ids) != index.ntotal:
    raise ValueError(
        "FAISS index and chunk_ids.npy have different "
        "numbers of entries. Rebuild both together."
    )



def tokenize(text):

    return text.lower().split()


def load_documents(db_path=DATABASE_URL):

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
                c.token_count,

                a.title,
                a.journal,
                a.publication_date,
                a.article_type,
                a.source_url

            FROM chunks c

            LEFT JOIN articles a
                ON c.pmcid = a.pmcid
                AND c.version = a.version

            ORDER BY c.chunk_id
        """)

        rows = cursor.fetchall()

        documents = [
            row["chunk_text"] or ""
            for row in rows
        ]

        chunk_ids = [
            row["chunk_id"]
            for row in rows
        ]

        chunk_metadata = {
            row["chunk_id"]: dict(row)
            for row in rows
        }

        return chunk_ids, documents, chunk_metadata

    finally:

        conn.close()


# Load database chunks once.

chunk_ids, documents, chunk_metadata = load_documents()


# Map chunk IDs to metadata.

chunk_id_to_position = {
    chunk_id: position
    for position, chunk_id in enumerate(chunk_ids)
}


# ============================================================
# BUILD BM25 INDEX
# ============================================================

def build_bm25(documents):

    tokenized_documents = [
        tokenize(document)
        for document in documents
    ]

    return BM25Okapi(tokenized_documents)


bm25 = build_bm25(documents)


def bm25_search(query, top_k=10):

    scores = bm25.get_scores(
        tokenize(query)
    )

    indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for i in indices:

        score = float(scores[i])

        if score <= 0:
            continue

        chunk_id = chunk_ids[i]

        results.append({
            **chunk_metadata[chunk_id],
            "score": score
        })

    return results


def dense_search(query, top_k=10):

    query_embedding = encode(
        [query],
        query_tokenizer,
        query_model,
        max_length=64
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    if query_embedding.ndim == 1:
        query_embedding = query_embedding.reshape(1, -1)

    if query_embedding.shape[1] != index.d:
        raise ValueError(
            f"Embedding dimension {query_embedding.shape[1]} "
            f"does not match FAISS dimension {index.d}."
        )

    search_k = min(top_k, index.ntotal)

    scores, indices = index.search(
        query_embedding,
        search_k
    )

    results = []

    for score, position in zip(
        scores[0],
        indices[0]
    ):

        if position == -1:
            continue

        chunk_id = int(
            faiss_chunk_ids[position]
        )

        metadata = chunk_metadata.get(chunk_id)

        if metadata is None:
            continue

        results.append({
            **metadata,
            "score": float(score)
        })

    return results


def hybrid_search(
    query,
    top_k=10,
    candidate_k=50,
    rrf_k=60
):

    bm25_results = bm25_search(
        query,
        top_k=candidate_k
    )

    dense_results = dense_search(
        query,
        top_k=candidate_k
    )

    # Store fused scores by chunk ID.

    fused_scores = {}

    # Calculate reciprocal-rank contributions
    # separately for each retrieval method.

    for ranking in (bm25_results, dense_results):

        for rank, result in enumerate(
            ranking,
            start=1
        ):

            chunk_id = result["chunk_id"]

            contribution = 1.0 / (
                rrf_k + rank
            )

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0)
                + contribution
            )

    # Sort by combined RRF score.

    fused_results = sorted(
        [
            {
                **chunk_metadata[chunk_id],
                "rrf_score": score
            }
            for chunk_id, score in fused_scores.items()
            if chunk_id in chunk_metadata
        ],
        key=lambda x: x["rrf_score"],
        reverse=True
    )

    return fused_results[:top_k]


def rerank_search(
    query,
    top_k=10,
    candidate_k=50
):

    candidates = hybrid_search(
        query,
        top_k=candidate_k,
        candidate_k=candidate_k
    )

    if not candidates:
        return []

    # Construct query-passage pairs.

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

    # Score query-passage relevance.

    scores = reranker.predict(
        pairs,
        batch_size=8,
        show_progress_bar=False
    )

    results = []

    for candidate, score in zip(
        candidates,
        scores
    ):

        results.append({
            **candidate,
            "reranker_score": float(score)
        })

    results.sort(
        key=lambda x: x["reranker_score"],
        reverse=True
    )

    return results[:top_k]
