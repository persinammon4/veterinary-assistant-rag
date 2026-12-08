# Streamlit app image. Works on CPU-only machines and, when started with
# docker-compose.gpu.yml on a host with the NVIDIA Container Toolkit, on an
# NVIDIA GPU: the Linux x86_64 torch wheels on PyPI bundle the CUDA runtime,
# so no CUDA base image is needed (only the host driver).
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face cache lives on a named volume (see docker-compose.yml) so the
# MedCPT encoder and reranker download once, not on every container rebuild.
ENV HF_HOME=/app/model_cache \
    HF_HUB_CACHE=/app/model_cache/hub \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -fs http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
