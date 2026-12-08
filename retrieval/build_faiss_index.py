
"""
Build the FAISS HNSW index + chunk-ID map for one SQLite corpus.

    python -m retrieval.build_faiss_index --db-path data/veterinary_pmc.db

Writes data/indexes/veterinary_hnsw_<db_name>.index and
data/indexes/chunk_ids_<db_name>.npy. On a GPU (CUDA/XPU) embeddings run
in fp16 with large batches, so a few thousand chunks take well under a
minute on an L4.
"""

import argparse
import os
import sqlite3

# torch before faiss (OpenMP clash on macOS); see retrieval_algorithms.py.
import torch  # noqa: F401
import faiss
import numpy as np
from tqdm import tqdm

from .generate_embeddings import (
    encode_batch,
    get_device,
    load_encoder,
    MAX_LENGTH,
)

INDEX_DIR = "data/indexes"
ARTICLE_MODEL_NAME = "ncbi/MedCPT-Article-Encoder"

BATCH_SIZE = 32


def default_batch_size():

    return 128 if get_device().type in ("cuda", "xpu") else BATCH_SIZE


def build_faiss_index(db_name, db_path, batch_size=None):

    os.makedirs(INDEX_DIR, exist_ok=True)

    tokenizer, model = load_encoder(ARTICLE_MODEL_NAME)

    batch_size = batch_size or default_batch_size()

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
                # fp16 autocast on CUDA/XPU, fp32 on CPU.
                embeddings = encode_batch(
                    texts,
                    tokenizer,
                    model,
                    max_length=MAX_LENGTH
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


def main():

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--db-path", required=True,
                        help="SQLite corpus with a `chunks` table")
    parser.add_argument("--db-name", default=None,
                        help="Name used in output files "
                             "(default: DB file name without .db)")
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    db_name = args.db_name or os.path.splitext(
        os.path.basename(args.db_path)
    )[0]

    build_faiss_index(db_name, args.db_path, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
