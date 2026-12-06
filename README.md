# veterinary-assistant-rag

Run `python -m retrieval.build_faiss_index` to build FAISS for faster embedding lookup.

Download ollama before running `pipeline.py`.

Run `pipeline.py` to download, pre-process data, compare retrieval rankings.

Run `streamlit run app.py` to ask the LLM questions.