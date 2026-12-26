# Production Deployment Guide

## Service Ports and Routing
The FastAPI backend listens on port 8080 inside the container and is exposed on host port 8080. ChromaDB runs as a dedicated Docker service named `chromadb` listening on port 8000, using a persistent named volume called `chroma_data` mounted at `/data`.

## Rolling Restarts
To deploy a code update without wiping vector embeddings, run `docker compose up --build -d api`. Never run `docker compose down -v` in production, because the `-v` flag deletes the `chroma_data` volume and erases all indexed documents.

## Model Configuration
Embeddings are generated locally via Ollama using `nomic-embed-text` (768 dimensions). Chat generation and relevance grading use `llama3.2`. Containers on Windows and macOS reach the host Ollama service through `http://host.docker.internal:11434`.

## Retry Limits
The LangGraph workflow caps query rewriting at `MAX_RETRIES=2`. If retrieved chunks still fail relevance grading after two rewrites, the assistant must refuse to speculate and state that the answer was not found in the indexed documentation.