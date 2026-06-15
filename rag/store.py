"""Vector store: build and query a local ChromaDB collection using Ollama
embeddings. Mirrors the embedding approach from the original projects
(ollama.embeddings → chromadb.PersistentClient)."""
import os
import uuid

import chromadb
import ollama

from config import EMBED_MODEL, PERSIST_DIR, COLLECTION, TOP_K


def _client() -> "chromadb.ClientAPI":
    os.makedirs(PERSIST_DIR, exist_ok=True)
    return chromadb.PersistentClient(path=PERSIST_DIR)


def embed(text: str) -> list[float]:
    return ollama.embeddings(model=EMBED_MODEL, prompt=text)["embedding"]


def build(documents) -> int:
    """(Re)build the collection from a list of LangChain Documents."""
    client = _client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION)

    for doc in documents:
        collection.add(
            ids=[str(uuid.uuid4())],
            documents=[doc.page_content],
            metadatas=[{"source": doc.metadata.get("source", "unknown")}],
            embeddings=[embed(doc.page_content)],
        )
    return collection.count()


def query(prompt: str, top_k: int = TOP_K):
    """Return (passages, sources) for the most relevant chunks."""
    collection = _client().get_collection(COLLECTION)
    res = collection.query(query_embeddings=[embed(prompt)], n_results=top_k)
    passages = res["documents"][0] if res["documents"] else []
    sources = [m.get("source", "unknown") for m in res["metadatas"][0]] if res["metadatas"] else []
    return passages, sources
