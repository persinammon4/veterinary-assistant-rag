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

BATCH_SIZE = 16
MAX_LENGTH = 512

USE_FP16 = True


def get_device():
    """Select Intel, NVIDIA, or CPU."""

    override = os.environ.get("VET_RAG_DEVICE")

    if override:
        device = torch.device(override)

        if device.type == "xpu" and not torch.xpu.is_available():
            raise RuntimeError("Intel XPU is not available.")

        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

        return device

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


@lru_cache(maxsize=None)
def load_encoder(model_name):

    device = get_device()

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModel.from_pretrained(model_name)

    model = model.to(device)

    model.eval()

    print(f"Loaded {model_name}")
    print(f"Device: {device}")

    return tokenizer, model


from contextlib import nullcontext

def encode_batch(texts, tokenizer, model, max_length=512):

    device = next(model.parameters()).device

    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Mixed precision for Intel and NVIDIA GPUs
    if device.type in ("xpu", "cuda") and USE_FP16:

        context = torch.autocast(
            device_type=device.type,
            dtype=torch.float16
        )

    else:
        context = nullcontext()

    with torch.inference_mode():

        with context:

            outputs = model(**inputs)

            # CLS pooling
            vectors = outputs.last_hidden_state[:, 0, :]

            # Normalize embeddings in FP32
            vectors = torch.nn.functional.normalize(
                vectors.float(),
                p=2,
                dim=1
            )

    vectors = vectors.cpu().numpy().astype(np.float32)

    del inputs, outputs

    return vectors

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



def generate_embeddings(
    db_name,
    db_url,
    batch_size=BATCH_SIZE,
    max_length=MAX_LENGTH
):
    """
    Generate MedCPT article embeddings using Intel XPU,
    NVIDIA CUDA, or CPU.

    Saves:
        - Normalized embeddings (.npy)
        - FAISS HNSW index (.index)
        - Chunk ID mapping (.npy)
    """

    # --------------------------------------------------
    # 1. Load model and configure device
    # --------------------------------------------------

    article_tokenizer, article_model = load_encoder(ARTICLE_MODEL)

    device = next(article_model.parameters()).device

    dimension = article_model.config.hidden_size

    print("\n========== EMBEDDING CONFIGURATION ==========")
    print(f"Model: {ARTICLE_MODEL}")
    print(f"Device: {device}")
    print(f"Batch size: {batch_size}")
    print(f"Maximum sequence length: {max_length}")
    print(f"Mixed precision: {USE_FP16}")
    
    if device.type == "xpu":
        print(f"GPU: {torch.xpu.get_device_name(0)}")

    elif device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print("=============================================\n")

    # --------------------------------------------------
    # 2. Connect to SQLite
    # --------------------------------------------------

    conn = sqlite3.connect(db_url)

    embeddings_file = None
    progress = None

    try:

        total = conn.execute("""
            SELECT COUNT(*)
            FROM chunks
            WHERE chunk_text IS NOT NULL
        """).fetchone()[0]

        if total == 0:
            print("No documents to embed.")
            return

        print(f"Total chunks: {total:,}")
        print(f"Embedding dimension: {dimension}")

        # --------------------------------------------------
        # 3. Create output directories
        # --------------------------------------------------

        embedding_dir = Path(
            "data/document_embeddings_data"
        )

        embedding_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        index_dir = Path("data")
        index_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        embedding_path = (
            embedding_dir / f"{db_name}.npy"
        )

        index_path = (
            index_dir / f"veterinary_hnsw_{db_name}.index"
        )

        ids_path = (
            index_dir / f"chunk_ids_{db_name}.npy"
        )

        # --------------------------------------------------
        # 4. Initialize memory-mapped embedding storage
        # --------------------------------------------------

        # embeddings_file = np.lib.format.open_memmap(
        #     str(embedding_path),
        #     mode="w+",
        #     dtype=np.float32,
        #     shape=(total, dimension)
        # )

        embeddings_file = np.lib.format.open_memmap(
            "data/veterinary_adaptive_chunking.npy",
            mode="w+",
            dtype=np.float32,
            shape=(total, dimension)
        )


        # --------------------------------------------------
        # 5. Initialize FAISS HNSW index
        # --------------------------------------------------

        index = faiss.IndexHNSWFlat(
            dimension,
            32,
            faiss.METRIC_INNER_PRODUCT
        )

        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = 64

        # --------------------------------------------------
        # 6. Stream chunks from SQLite
        # --------------------------------------------------

        cursor = conn.execute("""
            SELECT chunk_id, chunk_text
            FROM chunks
            WHERE chunk_text IS NOT NULL
            ORDER BY chunk_id
        """)

        chunk_ids = []
        position = 0

        # --------------------------------------------------
        # 7. Generate embeddings in batches
        # --------------------------------------------------

        with torch.inference_mode():

            progress = tqdm(
                total=total,
                desc="Generating embeddings",
                unit="chunks"
            )

            while True:

                rows = cursor.fetchmany(batch_size)

                if not rows:
                    break

                ids = [row[0] for row in rows]
                texts = [row[1] for row in rows]

                # Encode using XPU / CUDA / CPU
                vectors = encode_batch(
                    texts,
                    article_tokenizer,
                    article_model,
                    max_length=max_length
                )

                # Ensure FAISS receives contiguous FP32 arrays
                vectors = np.ascontiguousarray(
                    vectors,
                    dtype=np.float32
                )

                # Write embeddings to disk
                end = position + len(vectors)

                embeddings_file[position:end] = vectors

                # Insert batch into FAISS
                index.add(vectors)

                # Preserve vector-to-chunk mapping
                chunk_ids.extend(ids)

                position = end

                # Update progress and ETA
                progress.update(len(rows))

                progress.set_postfix({
                    "chunks/sec": f"{position / max(progress.format_dict.get('elapsed', 1), 1):.1f}",
                    "GPU": device.type
                })

                del vectors, rows, texts, ids

        progress.close()
        progress = None

        # --------------------------------------------------
        # 8. Validate results
        # --------------------------------------------------

        if position != total:
            raise RuntimeError(
                f"Embedding mismatch: expected {total}, "
                f"generated {position}"
            )

        if index.ntotal != total:
            raise RuntimeError(
                f"FAISS mismatch: expected {total}, "
                f"indexed {index.ntotal}"
            )

        # --------------------------------------------------
        # 9. Persist embeddings and FAISS index
        # --------------------------------------------------

        embeddings_file.flush()

        faiss.write_index(
            index,
            str(index_path)
        )

        np.save(
            str(ids_path),
            np.asarray(chunk_ids)
        )

        # --------------------------------------------------
        # 10. Completion summary
        # --------------------------------------------------

        print("\n========== EMBEDDING COMPLETE ==========")
        print(f"Total embeddings: {position:,}")
        print(f"Embedding dimension: {dimension}")
        print(f"FAISS vectors: {index.ntotal:,}")
        print(f"Device used: {device}")
        print(f"Embeddings: {embedding_path}")
        print(f"FAISS index: {index_path}")
        print(f"Chunk IDs: {ids_path}")
        print("========================================")

    finally:

        if progress is not None:
            progress.close()

        if embeddings_file is not None:
            embeddings_file.flush()
            del embeddings_file

        conn.close()

        if device.type == "xpu":
            torch.xpu.empty_cache()

        elif device.type == "cuda":
            torch.cuda.empty_cache()
