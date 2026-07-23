# Corporate Credit Risk Decision Engine - Container Image
# Works with any container-based host: Render, Railway, Fly.io, AWS App Runner,
# Google Cloud Run, Azure Container Apps, etc.

FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Train the model at build time so the container starts instantly.
# (app.py will also auto-train on first boot if this step is skipped
# or if the artifact is missing for any reason.)
RUN python train.py

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
