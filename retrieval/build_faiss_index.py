import os
import sqlite3
import faiss
import numpy as np
import torch

from transformers import AutoTokenizer, AutoModel
from .generate_embeddings import encode

DB_PATH = "data/veterinary_pmc.db"
INDEX_DIR = "data/indexes"
INDEX_PATH = os.path.join(INDEX_DIR, "veterinary_hnsw.index")
CHUNK_IDS_PATH = os.path.join(INDEX_DIR, "chunk_ids.npy")

ARTICLE_MODEL_NAME = "ncbi/MedCPT-Article-Encoder"

BATCH_SIZE = 32

os.makedirs(INDEX_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(ARTICLE_MODEL_NAME)
model = AutoModel.from_pretrained(ARTICLE_MODEL_NAME).to(device)
model.eval()

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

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

faiss.write_index(index, INDEX_PATH)
np.save(CHUNK_IDS_PATH, np.asarray(all_chunk_ids, dtype=np.int64))

print(f"Saved FAISS index: {INDEX_PATH}")
print(f"Total indexed chunks: {index.ntotal}")