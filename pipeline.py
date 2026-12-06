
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
from ingestion.ingest_pmc import main
from preprocessing.clean_database import drop_rows
from retrieval.retrieval_algorithms import (
    bm25_search,
    dense_search,
    hybrid_search,
    rerank_search
)
from retrieval.generate_embeddings import generate_embeddings
import pandas as pd
from generation.rag_llm_prompt import generate_differentials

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
    main() # ingest documents from open access S3 bucket
    drop_rows()
    generate_embeddings()

    rankings = {"BM25 Search":bm25_search(TEST_QUERY), "Dense Search": dense_search(TEST_QUERY), "Hybrid Search": hybrid_search(TEST_QUERY), "Rerank of Hybrid Search": rerank_search(TEST_QUERY)}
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
    rankings = {"BM25 Search":bm25_search(TEST_QUERY), "Dense Search": dense_search(TEST_QUERY), "Hybrid Search": hybrid_search(TEST_QUERY), "Rerank of Hybrid Search": rerank_search(TEST_QUERY)}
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



run()