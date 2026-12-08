
"""
pipeline.py

Central orchestration for Veterinary Differential
Diagnosis RAG Assistant.

Workflow:
    Patient Input
        -> Query Processing
        -> BM25 Retrieval
        -> Dense Retrieval
        -> Reciprocal Rank Fusion
        -> Species Filtering
        -> Cross-Encoder Reranking
        -> Evidence Selection
        -> LLM Generation
        -> Citation Validation
        -> Structured Output
"""
from ingestion.ingest_pmc import main, print_statistics_dbpath
from preprocessing.clean_database import drop_rows
from retrieval.retrieval_algorithms import (
    bm25_search,
    dense_search,
    hybrid_search,
    rerank_search
)
from retrieval.generate_embeddings import generate_embeddings
from retrieval.build_faiss_index import build_faiss_index
import pandas as pd
from generation.rag_llm_prompt import generate_differentials

dbs = [{"db_name": "veterinary_fixed_chunking", "db_path": "data/veterinary_fixed_chunking.db"},
       {"db_name": "veterinary_adaptive_chunking", "db_path": "data/veterinary_adaptive_chunking.db"}]

# self-invented similarity metric
def compare_ranking_similarity_threshold(ranking_1, ranking_2, threshold):
    similarities = {}
    threshold = int(threshold)
    number_entries = min(len(ranking_1), len(ranking_2))
    tally = 0
    for idx in range(number_entries):
        for i in range(max(0, idx-threshold), min(number_entries, idx+threshold)):
            if ranking_1[idx]["chunk_id"] == ranking_2[i]["chunk_id"]:
                tally += 1

    return tally / number_entries

TEST_QUERY = "My King Cavalier puppy is vomiting and shivering after eating an unknown body. It may have a heart murmer. What should I do?"

def run_full():
    # comment this out for most cases
    main() # ingest documents from open access S3 bucket
    for db_name_dict in dbs: # around ~line 33
        db_name = db_name_dict["db_name"]
        db_path = db_name_dict["db_path"]
        drop_rows(db_path)
        generate_embeddings(db_name, db_path)
        build_faiss_index(db_name, db_path)
        chunk_ids_path = f"data/chunk_ids_{db_name}.npy"
        index_path = f"data/indexes/veterinary_hnsw_{db_name}.index"
        rankings = {"BM25 Search":bm25_search(db_path=db_path, index_path=index_path, chunk_ids_path=chunk_ids_path, query=TEST_QUERY), "Dense Search": dense_search(db_path=db_path, index_path=index_path, chunk_ids_path=chunk_ids_path, query=TEST_QUERY), "Hybrid Search": hybrid_search(db_path=db_path, index_path=index_path, chunk_ids_path=chunk_ids_path, query=TEST_QUERY), "Rerank of Hybrid Search": rerank_search(db_path=db_path, index_path=index_path, chunk_ids_path=chunk_ids_path, query=TEST_QUERY)}
        rankings_cols = ["BM25 Search", "Dense Search", "Hybrid Search", "Rerank of Hybrid Search"]

        matrix = pd.DataFrame(
            index=rankings_cols,
            columns=rankings_cols,
            dtype=float
        )

        for row in rankings_cols:
            for col in rankings_cols:
                matrix.loc[row, col] = compare_ranking_similarity_threshold(rankings[row], rankings[col])

        print(matrix)


def run():
    for db_name_dict in dbs: # around ~line 33
        db_name = db_name.split(".db")[0]
        chunk_ids_path = f"data/chunk_ids_{db_name}.npy"
        index_path = f"data/indexes/veterinary_hnsw_{db_name}.index"
        db_path = db_name
        rankings = {"BM25 Search":bm25_search(db_path=db_path, index_path=index_path, chunk_ids_path=chunk_ids_path, query=TEST_QUERY), "Dense Search": dense_search(db_path=db_path, index_path=index_path, chunk_ids_path=chunk_ids_path, query=TEST_QUERY), "Hybrid Search": hybrid_search(db_path=db_path, index_path=index_path, chunk_ids_path=chunk_ids_path, query=TEST_QUERY), "Rerank of Hybrid Search": rerank_search(db_path=db_path, index_path=index_path, chunk_ids_path=chunk_ids_path, query=TEST_QUERY)}
        rankings_cols = ["BM25 Search", "Dense Search", "Hybrid Search", "Rerank of Hybrid Search"]

        matrix = pd.DataFrame(
            index=rankings_cols,
            columns=rankings_cols,
            dtype=float
        )

        for row in rankings_cols:
            for col in rankings_cols:
                matrix.loc[row, col] = compare_ranking_similarity_threshold(rankings[row], rankings[col], 3)

        print(matrix)
        print(generate_differentials(TEST_QUERY, rankings["BM25 Search"]))
        print(generate_differentials(TEST_QUERY, rankings["Dense Search"]))
        print(generate_differentials(TEST_QUERY, rankings["Hybrid Search"]))
        print(generate_differentials(TEST_QUERY, rankings["Rerank of Hybrid Search"]))

# run_full()

# db_name = "veterinary_fixed_chunking"
# chunk_ids_path = f"data/indexes/chunk_ids.npy"
# index_path = f"data/indexes/veterinary_hnsw.index"
# db_path = "data/veterinary_fixed_chunking.db"
# rankings = {"BM25 Search":bm25_search(db_path=db_path, index_path=index_path, chunk_ids_path=chunk_ids_path, query=TEST_QUERY), "Dense Search": dense_search(db_path=db_path, index_path=index_path, chunk_ids_path=chunk_ids_path, query=TEST_QUERY), "Hybrid Search": hybrid_search(db_path=db_path, index_path=index_path, chunk_ids_path=chunk_ids_path, query=TEST_QUERY), "Rerank of Hybrid Search": rerank_search(db_path=db_path, index_path=index_path, chunk_ids_path=chunk_ids_path, query=TEST_QUERY)}
# rankings_cols = ["BM25 Search", "Dense Search", "Hybrid Search", "Rerank of Hybrid Search"]

# matrix = pd.DataFrame(
#     index=rankings_cols,
#     columns=rankings_cols,
#     dtype=float
# )

# for row in rankings_cols:
#     for col in rankings_cols:
#         matrix.loc[row, col] = compare_ranking_similarity_threshold(rankings[row], rankings[col], 3)

# print(matrix)

db_name = "veterinary_adaptive_chunking_backup"
db_path = "data/veterinary_adaptive_chunking_backup.db"
drop_rows(db_path)
generate_embeddings(db_name, db_path)
build_faiss_index(db_name, db_path)
chunk_ids_path = f"data/chunk_ids_{db_name}.npy"
index_path = f"data/indexes/veterinary_hnsw_{db_name}.index"
rankings = {"BM25 Search":bm25_search(db_path=db_path, index_path=index_path, chunk_ids_path=chunk_ids_path, query=TEST_QUERY), "Dense Search": dense_search(db_path=db_path, index_path=index_path, chunk_ids_path=chunk_ids_path, query=TEST_QUERY), "Hybrid Search": hybrid_search(db_path=db_path, index_path=index_path, chunk_ids_path=chunk_ids_path, query=TEST_QUERY), "Rerank of Hybrid Search": rerank_search(db_path=db_path, index_path=index_path, chunk_ids_path=chunk_ids_path, query=TEST_QUERY)}
rankings_cols = ["BM25 Search", "Dense Search", "Hybrid Search", "Rerank of Hybrid Search"]

matrix = pd.DataFrame(
    index=rankings_cols,
    columns=rankings_cols,
    dtype=float
)

for row in rankings_cols:
    for col in rankings_cols:
        matrix.loc[row, col] = compare_ranking_similarity_threshold(rankings[row], rankings[col])

print(matrix)
