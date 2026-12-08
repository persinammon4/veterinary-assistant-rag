
import os
import sqlite3
import faiss
import numpy as np
from tqdm import tqdm

from .generate_embeddings import (
    encode,
    load_encoder,
    MAX_LENGTH,
)

INDEX_DIR = "data/indexes"
ARTICLE_MODEL_NAME = "ncbi/MedCPT-Article-Encoder"

BATCH_SIZE = 32

os.makedirs(INDEX_DIR, exist_ok=True)

# Load the article encoder once.
tokenizer, model = load_encoder(ARTICLE_MODEL_NAME)


def build_faiss_index(db_name, db_path, batch_size=BATCH_SIZE):

    index_path = os.path.join(
        INDEX_DIR,
        f"veterinary_hnsw_{db_name}.index"
    )

    chunk_ids_path = os.path.join(
        INDEX_DIR,
        f"chunk_ids_{db_name}.npy"
    )

    conn = sqlite3.connect(db_path)

    try:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT COUNT(*)
            FROM chunks
            WHERE chunk_text IS NOT NULL
        """)

        total_chunks = cursor.fetchone()[0]

        if total_chunks == 0:
            raise RuntimeError("No chunks found in the database.")

        cursor.execute("""
            SELECT chunk_id, chunk_text
            FROM chunks
            WHERE chunk_text IS NOT NULL
            ORDER BY chunk_id
        """)

        index = None
        all_chunk_ids = []

        with tqdm(
            total=total_chunks,
            desc=f"Indexing {db_name}",
            unit="chunks"
        ) as progress:

            while True:

                rows = cursor.fetchmany(batch_size)

                if not rows:
                    break

                chunk_ids = [row[0] for row in rows]
                texts = [row[1] for row in rows]

                # Generate embeddings using the configured device.
                embeddings = encode(
                    texts,
                    tokenizer,
                    model,
                    max_length=MAX_LENGTH,
                    batch_size=batch_size
                )

                embeddings = np.ascontiguousarray(
                    embeddings,
                    dtype=np.float32
                )

                if embeddings.ndim != 2:
                    raise ValueError(
                        f"Expected 2D embeddings, got {embeddings.shape}"
                    )

                # Initialize the FAISS index from the first batch.
                if index is None:

                    dimension = embeddings.shape[1]

                    index = faiss.IndexHNSWFlat(
                        dimension,
                        32,
                        faiss.METRIC_INNER_PRODUCT
                    )

                    index.hnsw.efConstruction = 200
                    index.hnsw.efSearch = 64

                # Normalize for cosine similarity via inner product.
                # Remove this if encode() already returns normalized vectors.
                faiss.normalize_L2(embeddings)

                index.add(embeddings)

                all_chunk_ids.extend(chunk_ids)

                progress.update(len(chunk_ids))
                progress.set_postfix(
                    indexed=index.ntotal
                )

        if index.ntotal != total_chunks:
            raise RuntimeError(
                f"Index mismatch: expected {total_chunks}, "
                f"indexed {index.ntotal}"
            )

        # Persist index and corresponding chunk IDs.
        faiss.write_index(index, index_path)

        np.save(
            chunk_ids_path,
            np.asarray(all_chunk_ids, dtype=np.int64)
        )

        print(f"Saved FAISS index: {index_path}")
        print(f"Saved chunk IDs: {chunk_ids_path}")
        print(f"Total indexed chunks: {index.ntotal}")
        print(f"Embedding dimension: {index.d}")

        return index

    finally:
        conn.close()
