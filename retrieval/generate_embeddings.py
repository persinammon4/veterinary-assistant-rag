import os
import sqlite3
from functools import lru_cache

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
import faiss
from tqdm import tqdm
from pathlib import Path



QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"
ARTICLE_MODEL = "ncbi/MedCPT-Article-Encoder"

BATCH_SIZE = 8
MAX_LENGTH = 512


def get_device():
    """
    CUDA if available, else CPU. Set VET_RAG_DEVICE (cpu, mps, cuda) to
    override. Apple's MPS is opt-in: on 16 GB Macs it ran out of memory
    embedding 512-token chunks after the reranker had run.
    """
    if os.environ.get("VET_RAG_DEVICE"):
        return torch.device(os.environ["VET_RAG_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@lru_cache(maxsize=None)
def load_encoder(model_name):
    """
    Load a Hugging Face tokenizer/model pair once per process.

    Models used to be loaded at import time, which made every
    `import` of this module pay for MedCPT + the reranker.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(get_device())
    model.eval()
    return tokenizer, model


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

        del inputs, outputs, embeddings

    # MPS keeps a buffer per padded batch shape; release them so long
    # embedding runs do not exhaust unified memory.
    if device.type == "mps":
        torch.mps.empty_cache()

    return np.concatenate(
        all_embeddings,
        axis=0
    )


def generate_embeddings(db_name, db_url):
    # Configure model
    article_tokenizer, article_model = load_encoder(ARTICLE_MODEL)

    device = next(article_model.parameters()).device

    # Determine number of documents
    conn = sqlite3.connect(db_url)
    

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
    path = Path(f"data/document_embeddings_data/{db_name}.npy")
    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.exists() or path.stat().st_size == 0:
        np.save(path, np.array([]))
    
    embeddings_file = np.lib.format.open_memmap(
        f"data/document_embeddings_data/{db_name}.npy",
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
        f"data/veterinary_hnsw_{db_name}.index"
    )

    # Save ID mapping
    np.save(
        f"data/chunk_ids_{db_name}.npy",
        np.array(chunk_ids)
    )

    conn.close()

    print("Embedding generation complete!")
    print("Total embeddings:", position)
    print("Embedding dimension:", dimension)
