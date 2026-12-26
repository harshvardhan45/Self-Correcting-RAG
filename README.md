# Self-Correcting Docs Copilot

FastAPI, LangGraph, and ChromaDB service that retrieves documentation, grades relevance, rewrites poor queries, and generates cited answers.

## Run

1. Install and start [Ollama](https://ollama.com/) on your computer.
2. Pull the local models used for chat and embeddings:

```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
```

3. Copy `.env.example` to `.env`. It points the API container to Ollama on the host at `host.docker.internal:11434`; no API key is needed.
4. Start the containers:

```bash
docker compose up --build
```

5. Ingest a document:

```bash
curl -X POST http://localhost:8080/ingest ^
  -H "Content-Type: application/json" ^
  -d "{\"documents\":[{\"source\":\"docker-guide.md\",\"content\":\"Use named volumes in docker-compose.yml to persist database files across docker compose down and up. Multi-stage builds keep production images small by discarding build dependencies.\"}]}"
```

6. Query the API:

```bash
curl -X POST http://localhost:8080/chat ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"How do I keep DB data when restarting containers?\"}"
```
