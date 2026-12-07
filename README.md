# veterinary-assistant-rag

Without Docker:

Run `python -m retrieval.build_faiss_index` to build FAISS for faster embedding lookup.

Download ollama before running `pipeline.py`.

Run `pipeline.py` to download, pre-process data, compare retrieval rankings.

Run `streamlit run app.py` to ask the LLM questions.

With Docker:

`docker build -t veterinary-rag . `

`docker compose up -d --build`

`docker exec -it ollama ollama pull qwen2.5:7b`

Check connection from Streamlit:

`docker exec -it veterinary-app python -c "import ollama; c=ollama.Client(host='http://ollama:11434'); print(c.list())"`