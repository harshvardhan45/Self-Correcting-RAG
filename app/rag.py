import os

from dotenv import load_dotenv
import chromadb
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()

COLLECTION_NAME = "docs_copilot"


def get_vectorstore() -> Chroma:
    client = chromadb.HttpClient(
        host=os.getenv("CHROMA_HOST", "localhost"),
        port=int(os.getenv("CHROMA_PORT", "8000")),
    )
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )
    return Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )


def ingest_texts(items: list[dict]) -> int:
    """
    items: [{"source": "docker.md", "content": "..."}]
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
    )
    docs: list[Document] = []
    for item in items:
        raw_doc = Document(
            page_content=item["content"],
            metadata={"source": item.get("source", "unknown")},
        )
        docs.extend(splitter.split_documents([raw_doc]))

    vs = get_vectorstore()
    vs.add_documents(docs)
    return len(docs)


def retrieve_docs(query: str, k: int = 4) -> list[Document]:
    vs = get_vectorstore()
    return vs.similarity_search(query, k=k)
