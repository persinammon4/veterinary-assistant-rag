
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
import ingestion.ingest_pmc as ingest_pmc
from preprocessing.clean_database import drop_rows

def run():
    ingest_pmc()
    drop_rows()
