# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile — Clinical Transcription Pipeline
# Designed for GCP Cloud Run (port 8080).
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY . .

# Create output directory for logs
RUN mkdir -p output

# Cloud Run expects the container to listen on PORT env var (default 8080)
ENV PORT=8080

EXPOSE 8080

# Single command — no flags, just REST
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT}"]
