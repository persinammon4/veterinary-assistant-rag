# veterinary-assistant-rag

Without Docker:

Run `python -m retrieval.build_faiss_index` to build FAISS for faster embedding lookup.

Download ollama before running `pipeline.py`.

Run `pipeline.py` to download, pre-process data, compare retrieval rankings.

Run `streamlit run app.py` to ask the LLM questions.

With Docker:

`docker compose up -d --build`

`docker compose exec ollama ollama pull qwen2.5:7b`

To check that the LLM has been pulled,
`docker compose exec ollama ollama list`

Go to `localhost:8501` for running app.