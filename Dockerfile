# Use an official Python image
FROM python:3.12-slim

# Set working directory inside container
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set Hugging Face cache directories
ENV HF_HOME=/app/model_cache
ENV HF_HUB_CACHE=/app/model_cache/hub
ENV TRANSFORMERS_CACHE=/app/model_cache/hub

# Copy requirements first (helps Docker caching)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source code
COPY . .

# Expose Streamlit port
EXPOSE 8501

# Connect to Ollama running on Windows
ENV OLLAMA_BASE_URL=http://host.docker.internal:11434

# Run Streamlit
CMD ["streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501"]
