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


I’ll walk through the app entry point, RAG pipeline, UI, and Docker setup so the explanation matches the code currently pushed to GitHub.

Read 
Completed with input: {
  "path": "c:\\Users\\HP\\Desktop\\self correcting using RAG\\app\\main.py"
}

Read 
Completed with input: {
  "path": "c:\\Users\\HP\\Desktop\\self correcting using RAG\\app\\graph.py"
}

Read 
Completed with input: {
  "path": "c:\\Users\\HP\\Desktop\\self correcting using RAG\\app\\rag.py"
}

Read 
Completed with input: {
  "path": "c:\\Users\\HP\\Desktop\\self correcting using RAG\\docker-compose.yml"
}

Read 
Completed with input: {
  "path": "c:\\Users\\HP\\Desktop\\self correcting using RAG\\requirements.txt"
}

Read 
Completed with input: {
  "path": "c:\\Users\\HP\\Desktop\\self correcting using RAG\\README.md"
}

Read 
Completed with input: {
  "path": "c:\\Users\\HP\\Desktop\\self correcting using RAG\\deployment-guide.md"
}

Read 
Completed with input: {
  "path": "c:\\Users\\HP\\Desktop\\self correcting using RAG\\.env.example"
}

## What the project does

This is a document question-answering app using **RAG**: it finds relevant passages in documents you add, then asks a language model to answer from those passages. “Self-correcting” means that if the first search finds no directly relevant passages, it rewrites the search query and retries.

## How a question flows through the app

1. You add a document in the sidebar. The UI sends its filename and content to `POST /ingest`.
2. FastAPI validates the request. The RAG code splits the document into overlapping chunks, creates embeddings with Ollama’s `nomic-embed-text`, and stores them in ChromaDB.
3. You ask a question in the chat. The UI sends it to `POST /chat`.
4. LangGraph retrieves up to four similar chunks. A grader checks whether each chunk directly answers the question—not merely whether it is on a related topic.
5. If no chunk passes, the graph rewrites the search query and retries, up to `MAX_RETRIES` (currently 2).
6. The generator answers from the retrieved context. A second check rejects answers with unsupported claims. If it cannot answer reliably, it returns: `I could not find this information in the indexed documents.`
7. The API returns the answer, source filenames, retry count, rewritten query, and a trace of the steps.

## Main project files

- `app/main.py` defines the FastAPI routes: `/` serves the UI, `/health` checks the service, `/ingest` indexes documents, and `/chat` runs the graph. `/docs` is FastAPI’s Swagger interface.
- `app/rag.py` connects to ChromaDB and Ollama, splits text into chunks, and provides ingestion and similarity search.
- `app/graph.py` implements retrieval, relevance grading, query rewriting, answer generation, and the fallback.
- `static/index.html` is the single-file black, white, and grey web interface. It submits the same JSON request shapes as the API and displays sources and self-correction details.
- `requirements.txt` pins the Python libraries.
- `Dockerfile` builds the FastAPI image.
- `docker-compose.yml` runs the API and ChromaDB. ChromaDB’s data is stored in a persistent Docker volume.
- `.env.example` shows the required configuration. Your real `.env` stays local and is excluded by `.gitignore`.
- `README.md` has setup and API examples. `deployment-guide.md` describes restarts and data persistence.


