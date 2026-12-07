import os
import sqlite3
import faiss
import numpy as np

from .generate_embeddings import encode, load_encoder, MAX_LENGTH

# DB_PATH = "data/veterinary_pmc.db"
INDEX_DIR = "data/indexes"
# INDEX_PATH = os.path.join(INDEX_DIR, "veterinary_hnsw.index")
# CHUNK_IDS_PATH = os.path.join(INDEX_DIR, "chunk_ids.npy")

ARTICLE_MODEL_NAME = "ncbi/MedCPT-Article-Encoder"

BATCH_SIZE = 32
os.makedirs(INDEX_DIR, exist_ok=True)

tokenizer, model = load_encoder(ARTICLE_MODEL_NAME)

def build_faiss_index(db_name, db_path):

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    index_path = os.path.join(INDEX_DIR, f"veterinary_hnsw_{db_name}.index")
    chunk_ids_path = os.path.join(INDEX_DIR, f"chunk_ids_{db_name}.npy")

    cursor.execute("""
        SELECT chunk_id, chunk_text
        FROM chunks
        WHERE chunk_text IS NOT NULL
        ORDER BY chunk_id
    """)

    # Build the HNSW index from the first batch.
    index = None
    all_chunk_ids = []

    while True:
        rows = cursor.fetchmany(BATCH_SIZE)

        if not rows:
            break

        chunk_ids = [row[0] for row in rows]
        texts = [row[1] for row in rows]

        embeddings = encode(
            texts,
            tokenizer,
            model,
            # encode() defaults to 64 tokens (a query length); without this
            # only the first ~50 words of each chunk were embedded.
            max_length=MAX_LENGTH,
            batch_size=BATCH_SIZE
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if index is None:
            dimension = embeddings.shape[1]

            index = faiss.IndexHNSWFlat(
                dimension,
                32,
                faiss.METRIC_INNER_PRODUCT
            )

            index.hnsw.efConstruction = 200
            index.hnsw.efSearch = 64

        faiss.normalize_L2(embeddings)
        index.add(embeddings)

        all_chunk_ids.extend(chunk_ids)

        print(f"Indexed {len(all_chunk_ids)} chunks")

    conn.close()

    if index is None:
        raise RuntimeError("No chunks found in the database.")

    faiss.write_index(index, index_path)
    np.save(chunk_ids_path, np.asarray(all_chunk_ids, dtype=np.int64))

    print(f"Saved FAISS index: {index_path}")
    print(f"Total indexed chunks: {index.ntotal}")