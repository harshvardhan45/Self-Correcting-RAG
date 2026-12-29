

# Project Overview

This project is a **local, self-correcting Retrieval-Augmented Generation (RAG) application** for querying indexed documentation.

It combines:

- **FastAPI** — REST API and web server
- **LangGraph** — retrieval and correction workflow
- **LangChain** — LLM and document abstractions
- **ChromaDB** — persistent vector database
- **Ollama** — local embeddings and chat model
- **Docker Compose** — service orchestration
- **HTML/CSS/JavaScript** — browser interface

The main purpose is:

> Retrieve relevant documentation, verify that retrieved text answers the question, rewrite the query if needed, and refuse to answer when evidence is insufficient.

Project setup instructions are provided in `README.md`.

---

# 1. Complete Request Flow

```text
Browser
  |
  | POST /ingest or POST /chat
  v
FastAPI
  |
  +-- /ingest --> Split text --> Generate embeddings --> Store in ChromaDB
  |
  +-- /chat --> LangGraph workflow
                    |
                    | 1. Retrieve document chunks
                    | 2. Grade document relevance
                    | 3. Rewrite query if necessary
                    | 4. Generate answer
                    | 5. Verify answer against context
                    v
                 JSON response
```

Ollama is used for:

- `nomic-embed-text` — converting text into embeddings
- `llama3.2` — document grading, query rewriting, answer generation, and answer verification

The main architecture is defined by `app/main.py`, `app/rag.py`, and `app/graph.py`.

---

# 2. Backend API

The FastAPI application is created in `app/main.py`.

```python
app = FastAPI(title="Self-Correcting Docs Copilot")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
```

This does two things:

1. Creates the FastAPI application.
2. Mounts the `static` directory for browser resources.

## Pydantic Request Models

```python
class DocItem(BaseModel):
    source: str
    content: str


class IngestRequest(BaseModel):
    documents: list[DocItem]


class ChatRequest(BaseModel):
    question: str
```

FastAPI automatically validates:

- Request JSON structure
- Field types
- Required fields
- Invalid JSON

For example, this is valid:

```json
{
  "documents": [
    {
      "source": "docker-guide.md",
      "content": "Use named volumes to preserve database data."
    }
  ]
}
```

This is invalid because `content` is missing:

```json
{
  "documents": [
    {
      "source": "docker-guide.md"
    }
  ]
}
```

---

# 3. API Endpoints

## `GET /`

Returns the main HTML page:

```python
@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")
```

## `GET /health`

Used for a basic application health check:

```python
@app.get("/health")
def health():
    return {"status": "ok"}
```

Example response:

```json
{
  "status": "ok"
}
```

## `POST /ingest`

Adds documents to the vector database:

```python
@app.post("/ingest")
def ingest(req: IngestRequest):
    count = ingest_texts([
        d.model_dump()
        for d in req.documents
    ])

    return {
        "status": "indexed",
        "chunks_added": count,
    }
```

Example call:

```powershell
curl -X POST http://localhost:8080/ingest `
  -H "Content-Type: application/json" `
  -d '{"documents":[{"source":"docker-guide.md","content":"Named volumes preserve database data."}]}'
```

Example response:

```json
{
  "status": "indexed",
  "chunks_added": 1
}
```

`d.model_dump()` converts each Pydantic object into a Python dictionary:

```python
{
    "source": "docker-guide.md",
    "content": "Named volumes preserve database data."
}
```

## `POST /chat`

Initializes the LangGraph state:

```python
result = copilot_graph.invoke({
    "question": req.question,
    "search_query": req.question,
    "documents": [],
    "generation": "",
    "retry_count": 0,
    "trace": [],
})
```

This state contains:

| Field | Purpose |
|---|---|
| `question` | Original question |
| `search_query` | Query sent to ChromaDB |
| `documents` | Retrieved and graded chunks |
| `generation` | Final answer |
| `retry_count` | Number of query rewrites |
| `trace` | Workflow diagnostic events |

The response is:

```python
return {
    "answer": result["generation"],
    "sources": list({
        d.metadata.get("source", "unknown")
        for d in result["documents"]
    }),
    "retries": result["retry_count"],
    "rewritten_query": (
        result["search_query"]
        if result["retry_count"]
        else None
    ),
    "trace": result["trace"],
}
```

Example:

```json
{
  "answer": "Use a named volume.",
  "sources": ["docker-guide.md"],
  "retries": 0,
  "rewritten_query": null,
  "trace": [
    "retrieve(query='How should database data be persisted?', found=4)",
    "grade_documents(kept=1/4)",
    "generate(grounded_answer)"
  ]
}
```

---

# 4. Document Ingestion and Retrieval

The RAG implementation is in `app/rag.py`.

## Environment Loading

```python
load_dotenv()
```

This loads variables from `.env`.

The application supports:

```dotenv
OLLAMA_BASE_URL=http://host.docker.internal:11434
CHROMA_HOST=chromadb
CHROMA_PORT=8000
MAX_RETRIES=2
```

This configuration is in `.env.example`.

## Connecting to ChromaDB

```python
client = chromadb.HttpClient(
    host=os.getenv("CHROMA_HOST", "localhost"),
    port=int(os.getenv("CHROMA_PORT", "8000")),
)
```

Inside Docker:

- Host: `chromadb`
- Port: `8000`

Outside Docker:

- Host: `localhost`
- Port: `8000`

## Embedding Model

```python
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url=os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434",
    ),
)
```

Documents and user queries are converted into numeric vectors using Ollama's `nomic-embed-text` model.

ChromaDB uses these vectors to perform semantic similarity search.

## Vector Store

```python
return Chroma(
    client=client,
    collection_name="docs_copilot",
    embedding_function=embeddings,
)
```

All documents belong to the `docs_copilot` collection.

---

# 5. Document Chunking

Long documents are divided into smaller chunks:

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80,
)
```

For a 1,200-character document:

- Each chunk has at most 500 characters.
- Consecutive chunks overlap by 80 characters.
- The overlap helps prevent a sentence or fact from being split and losing context.

Example:

```text
Chunk 1: characters 0–500
Chunk 2: characters 420–920
Chunk 3: characters 840–1200
```

The overlap is:

```text
Characters 420–500
Characters 840–920
```

## LangChain Document Creation

```python
raw_doc = Document(
    page_content=item["content"],
    metadata={
        "source": item.get("source", "unknown")
    },
)
```

Each chunk contains:

- `page_content` — searchable text
- `metadata.source` — source filename

Example:

```python
Document(
    page_content="Use named volumes to preserve database data.",
    metadata={"source": "docker-guide.md"},
)
```

## Storing the Chunks

```python
docs.extend(
    splitter.split_documents([raw_doc])
)
```

The chunks are eventually added to ChromaDB:

```python
vs.add_documents(docs)
```

The return value is the number of chunks created:

```python
return len(docs)
```

---

# 6. Vector Search

During chat, the system retrieves four similar chunks:

```python
return vs.similarity_search(query, k=4)
```

Similarity search means:

- The query is converted into an embedding.
- ChromaDB compares it with stored chunk embeddings.
- The closest four chunks are returned.

It does not guarantee that every result is relevant.

That is why the project has a document-grading step.

---

# 7. LangGraph Correction Workflow

The workflow is implemented in `app/graph.py`.

```python
workflow = StateGraph(GraphState)
```

The workflow is:

```text
START
  |
  v
retrieve
  |
  v
grade_documents
  |
  +-- Relevant document exists --> generate
  |
  +-- No relevant document and retries remain --> rewrite_query
  |                                                 |
  |                                                 v
  |                                             retrieve
  |
  +-- Retry limit reached --> generate fallback
  |
  v
END
```

## Graph State

```python
class GraphState(TypedDict):
    question: str
    search_query: str
    documents: List[Document]
    generation: str
    retry_count: int
    trace: List[str]
```

The state acts as shared memory between workflow nodes.

---

# 8. Retrieval Node

```python
def retrieve_node(state: GraphState) -> dict:
    query = (
        state.get("search_query")
        or state["question"]
    )

    docs = retrieve_docs(query, k=4)

    return {
        "documents": docs,
        "trace": state.get("trace", []) + [
            f"retrieve(query='{query}', found={len(docs)})"
        ],
    }
```

The node:

1. Uses `search_query` if available.
2. Falls back to the original question.
3. Retrieves up to four documents.
4. Records the retrieval in `trace`.

---

# 9. Document Grading

Every retrieved chunk is graded individually using a strict Pydantic model:

```python
class GradeDocuments(BaseModel):
    binary_score: Literal["yes", "no"] = Field(
        description=(
            "Does this chunk directly and explicitly "
            "answer the question?"
        )
    )
```

The output is constrained to:

```python
"yes"
```

or:

```python
"no"
```

The grader checks:

- Direct relevance
- Explicit facts
- Whether the chunk actually answers the question
- Whether it is merely topically similar

It does not allow the model to use outside knowledge.

For example:

```text
Question: What MAX_RETRIES value should be used?

Chunk: This service uses Llama and ChromaDB.
Result: no
```

```text
Question: What MAX_RETRIES value should be used?

Chunk: The retry limit is configured with MAX_RETRIES=2.
Result: yes
```

Only `"yes"` chunks are retained:

```python
filtered: List[Document] = []

for doc in state["documents"]:
    result = chain.invoke({...})

    if result.binary_score == "yes":
        filtered.append(doc)
```

The trace records the result:

```text
grade_documents(kept=1/4)
```

---

# 10. Query Rewriting

If no relevant documents remain and retries are available:

```python
if state.get("retry_count", 0) < MAX_RETRIES:
    return "rewrite_query"
```

The rewrite node tells the LLM to create a precise technical search query:

```python
rewritten = (
    prompt | llm
).invoke({
    "question": state["question"],
    "previous_query": (
        state.get("search_query")
        or state["question"]
    ),
}).content.strip()
```

It also increments the retry counter:

```python
new_count = (
    state.get("retry_count", 0) + 1
)
```

Example:

```text
Original:
"How do I stop container data disappearing?"

Rewritten:
"Docker named volumes persistent database storage container restarts"
```

The rewritten query is not necessarily returned to the generation model. It is primarily used for another vector search.

The maximum retry count is:

```python
MAX_RETRIES = int(
    os.getenv("MAX_RETRIES", "2")
)
```

Thus, by default:

- Initial retrieval: attempt 1
- First rewrite: attempt 2
- Second rewrite: attempt 3
- Third retrieval with no relevant chunk: refusal

---

# 11. Answer Generation

The generation node only receives filtered, relevant documents:

```python
docs = state["documents"]
```

If there are no documents:

```python
return {
    "generation": "I could not find this information in the indexed documents.",
    "trace": state["trace"] + [
        "generate(fallback_no_docs)"
    ],
}
```

This exact fallback is:

```python
NO_ANSWER = (
    "I could not find this information "
    "in the indexed documents."
)
```

The generation prompt requires the model to use only supplied context:

```text
Answer using only facts explicitly stated in the context.
Do not add outside knowledge, advice, assumptions, or speculation.
```

The context is constructed from document chunks:

```python
context = "\n\n".join(
    f"\n{d.page_content}"
    for d in docs
)
```

The final prompt contains:

```text
Question
Context
```

The model is told not to answer when the context is insufficient.

---

# 12. Answer Grading

Even after generation, the answer is checked against the context.

The answer grader has this schema:

```python
class GradeAnswer(BaseModel):
    binary_score: Literal["yes", "no"] = Field(
        description=(
            "Does the answer directly answer the question "
            "using only facts supported by the context?"
        )
    )
```

The final answer is rejected if:

- It contains unsupported details
- It uses outside knowledge
- It includes assumptions or speculation
- It does not directly answer the question
- The evidence is insufficient

Rejected answers are converted to the same safe fallback:

```python
if support.binary_score != "yes":
    return {
        "generation": NO_ANSWER,
        "trace": state["trace"] + [
            "generate(fallback_unsupported_answer)"
        ],
    }
```

This creates two important safeguards:

1. Relevant documents do not guarantee that the answer is correct.
2. The answer itself must be supported by those documents.

---

# 13. Routing Logic

The routing decision is:

```python
def decide_next(state: GraphState) -> str:
    if len(state["documents"]) > 0:
        return "generate"

    if state.get("retry_count", 0) < MAX_RETRIES:
        return "rewrite_query"

    return "generate"
```

There are three outcomes:

| Condition | Next node |
|---|---|
| Relevant chunks exist | `generate` |
| No relevant chunks and retry remains | `rewrite_query` |
| No relevant chunks and retry limit reached | `generate` fallback |

The initial retrieve is not itself a retry.

---

# 14. LangGraph Construction

The graph is assembled by:

```python
workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("grade_documents", grade_documents_node)
workflow.add_node("rewrite_query", rewrite_query_node)
workflow.add_node("generate", generate_node)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")

workflow.add_conditional_edges(
    "grade_documents",
    decide_next,
    {
        "generate": "generate",
        "rewrite_query": "rewrite_query",
    },
)

workflow.add_edge("rewrite_query", "retrieve")
workflow.add_edge("generate", END)
```

The final graph is compiled and reused:

```python
copilot_graph = build_graph()
```

It can therefore be invoked for every chat request.

---

# 15. Browser Interface

The frontend is implemented in `static/index.html`.

It consists of:

- A document-ingestion sidebar
- A source filename field
- A document-content textarea
- A chat conversation panel
- A message composer
- Loading animation
- Source and retry metadata
- Rewritten-query display
- Responsive mobile layout
- Accessible status messages

## Document Submission

The browser sends:

```javascript
fetch("/ingest", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
  },
  body: JSON.stringify({
    documents: [{
      source,
      content,
    }],
  }),
});
```

On success, the UI displays:

```text
Indexed successfully · 3 chunks added
```

## Chat Submission

The browser sends:

```javascript
fetch("/chat", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
  },
  body: JSON.stringify({
    question,
  }),
});
```

While waiting, the UI shows an animated typing indicator.

After receiving the response, it displays:

- The answer
- Retry count
- Source filenames
- Rewritten query, when one was used

## Enter-Key Behavior

```javascript
if (
  event.key === "Enter"
  && !event.shiftKey
  && !event.isComposing
) {
  event.preventEvent();
  chatForm.requestSubmit();
}
```

This makes:

- `Enter` — send
- `Shift + Enter` — newline

---

# 16. Docker Deployment

## Dockerfile

The API container is built from `Dockerfile`.

```dockerfile
FROM python:3.11-slim
WORKDIR /app
```

It uses Python 3.11 and creates `/app` as the working directory.

Dependencies are installed from `requirements.txt`:

```dockerfile
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
```

The application files are copied:

```dockerfile
COPY ./app ./app
COPY ./static ./static
```

Finally, Uvicorn starts FastAPI:

```dockerfile
CMD [
  "uvicorn",
  "app.main:app",
  "--host",
  "0.0.0.0",
  "--port",
  "8080"
]
```

---

# 17. Docker Compose

`docker-compose.yml` defines two services.

## ChromaDB

```yaml
chromadb:
  image: chromadb/chroma:0.5.23
  ports:
    - "8000:8000"
```

ChromaDB exposes port `8000`.

It also has persistent storage:

```yaml
volumes:
  - chroma_data:/chroma/chroma
```

The named volume keeps vector data when containers restart.

## API

```yaml
api:
  build: .
  ports:
    - "8080:8080"
  env_file:
    - .env
  depends_on:
    chromadb:
      condition: service_healthy
```

The API:

- Is built from the repository Dockerfile
- Uses host port `8080`
- Loads `.env`
- Starts only after ChromaDB passes its health check
- Restarts unless it is explicitly stopped

## Volume

```yaml
volumes:
  chroma_data:
```

Docker retains the vector database between normal restarts.

Do not use:

```powershell
docker compose down -v
```

because `-v` deletes `chroma_data`.

---

# 18. Ollama Configuration

Ollama runs on the host rather than inside Docker.

The API container reaches it using:

```text
http://host.docker.internal:11434
```

This is configured in `.env.example`.

Required Ollama models:

```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
```

Model roles:

| Model | Role |
|---|---|
| `llama3.2` | Generation and grading |
| `nomic-embed-text` | Document and query embeddings |

---

# 19. Dependencies

`requirements.txt` defines the Python packages:

| Package | Purpose |
|---|---|
| FastAPI | HTTP API |
| Uvicorn | ASGI server |
| Pydantic | Request and LLM output validation |
| python-dotenv | Environment variables |
| LangGraph | Agent/workflow control |
| LangChain | RAG abstractions |
| LangChain Ollama | Ollama integration |
| LangChain Chroma | Chroma integration |
| Text splitters | Document chunking |
| ChromaDB | Vector database |

---

# 20. Deployment and Persistence

Deployment guidance is in `deployment-guide.md`.

Rolling API deployment:

```powershell
docker compose up --build -d api
```

This rebuilds the API container but preserves the ChromaDB volume.

Normal container shutdown:

```powershell
docker compose down
```

Preserves the named volume.

Do not use:

```powershell
docker compose down -v
```

unless deleting the indexed knowledge base intentionally.

One documentation inconsistency exists:

- `deployment-guide.md` mentions `/data`.
- `docker-compose.yml` mounts ChromaDB at `/chroma/chroma`.

The Compose configuration should be treated as authoritative.

---

# 21. Strengths

- Runs entirely locally with Ollama
- Uses persistent vector storage
- Includes document relevance grading
- Supports query rewriting
- Includes answer factual-support grading
- Refuses unsupported answers
- Exposes trace information for debugging
- Provides a complete browser interface
- Requires no API-key-based cloud service
- Separates API, vector database, model runtime, and frontend responsibilities

# 22. Current Limitations

- No authentication or authorization
- No ingestion deduplication
- No document deletion endpoint
- No citation snippets, only source filenames
- No streaming chat responses
- No conversation memory
- No automated test suite in the visible project
- Source names may remain attached to an unsupported answer fallback
- Answer rewriting is not triggered after failed answer grading
- ChromaDB and Ollama are assumed to remain reachable
- The system does not validate data accuracy or detect outdated documents
