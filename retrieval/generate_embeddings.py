import sqlite3
import re
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
import faiss
from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi
from tqdm import tqdm


DATABASE_URL = "data/veterinary_pmc.db"
QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"
ARTICLE_MODEL = "ncbi/MedCPT-Article-Encoder"

query_tokenizer = AutoTokenizer.from_pretrained(QUERY_MODEL)
query_model = AutoModel.from_pretrained(QUERY_MODEL)

article_tokenizer = AutoTokenizer.from_pretrained(ARTICLE_MODEL)
article_model = AutoModel.from_pretrained(ARTICLE_MODEL)

reranker = CrossEncoder(
    "BAAI/bge-reranker-base"
)

BATCH_SIZE = 8
MAX_LENGTH = 512


def encode(
    texts,
    tokenizer,
    model,
    max_length=64,
    batch_size=32
):
    """
    Generate normalized MedCPT embeddings.

    Args:
        texts: List of text strings.
        tokenizer: Hugging Face tokenizer.
        model: Hugging Face transformer model.
        max_length: Maximum token sequence length.
        batch_size: Number of texts encoded per batch.

    Returns:
        NumPy array of shape (len(texts), embedding_dimension).
    """

    if not texts:
        return np.empty(
            (0, model.config.hidden_size),
            dtype=np.float32
        )

    device = next(model.parameters()).device

    model.eval()

    all_embeddings = []

    for start in range(0, len(texts), batch_size):

        batch = texts[start:start + batch_size]

        # Tokenize batch
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        # Generate embeddings
        with torch.inference_mode():

            outputs = model(**inputs)

            # Use CLS token representation
            embeddings = outputs.last_hidden_state[:, 0, :]

            # Normalize for cosine similarity
            embeddings = torch.nn.functional.normalize(
                embeddings,
                p=2,
                dim=1
            )

        all_embeddings.append(
            embeddings.cpu().numpy().astype(np.float32)
        )

    return np.concatenate(
        all_embeddings,
        axis=0
    )


def generate_embeddings():
    # Configure model
    article_model.eval()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    article_model.to(device)

    # Determine number of documents
    conn = sqlite3.connect(DATABASE_URL)

    total = conn.execute("""
        SELECT COUNT(*)
        FROM chunks
        WHERE chunk_text IS NOT NULL
    """).fetchone()[0]

    dimension = article_model.config.hidden_size

    # Initialize FAISS
    index = faiss.IndexHNSWFlat(
        dimension,
        32,
        faiss.METRIC_INNER_PRODUCT
    )

    index.hnsw.efConstruction = 200
    index.hnsw.efSearch = 64

    # Persist embeddings without loading everything into RAM
    embeddings_file = np.lib.format.open_memmap(
        "data/document_embeddings.npy",
        mode="w+",
        dtype=np.float32,
        shape=(total, dimension)
    )

    # Keep IDs in exactly the same order as FAISS vectors
    chunk_ids = []

    cursor = conn.execute("""
        SELECT chunk_id, chunk_text
        FROM chunks
        WHERE chunk_text IS NOT NULL
        ORDER BY chunk_id
    """)

    position = 0

    with torch.inference_mode():

        with tqdm(total=total, desc="Embedding documents") as progress:

            while True:

                rows = cursor.fetchmany(BATCH_SIZE) # batching takes advantage of GPU parallelism

                if not rows:
                    break

                ids = [row[0] for row in rows]
                texts = [row[1] for row in rows]

                inputs = article_tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors="pt"
                )

                inputs = {
                    key: value.to(device)
                    for key, value in inputs.items()
                }

                outputs = article_model(**inputs)

                vectors = outputs.last_hidden_state[:, 0, :]

                vectors = torch.nn.functional.normalize(
                    vectors,
                    p=2,
                    dim=1
                )

                vectors = vectors.cpu().numpy().astype("float32")

                # Save embeddings
                end = position + len(vectors)

                embeddings_file[position:end] = vectors

                # Add this batch to FAISS
                index.add(vectors)

                chunk_ids.extend(ids)

                position = end

                progress.update(len(rows))

                del inputs, outputs, vectors

    # Flush embeddings to disk
    embeddings_file.flush()

    # Save FAISS index
    faiss.write_index(
        index,
        "data/veterinary_hnsw.index"
    )

    # Save ID mapping
    np.save(
        "data/chunk_ids.npy",
        np.array(chunk_ids)
    )

    conn.close()

    print("Embedding generation complete!")
    print("Total embeddings:", position)
    print("Embedding dimension:", dimension)
