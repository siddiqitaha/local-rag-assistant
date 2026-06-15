"""Central configuration. Override any value with an environment variable."""
import os

# Models served by your local Ollama instance.
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.getenv("RAG_LLM_MODEL", "llama3")

# Where the Chroma vector store is persisted.
PERSIST_DIR = os.getenv("RAG_PERSIST_DIR", "./VectorStore")
COLLECTION = os.getenv("RAG_COLLECTION", "document_collection")

# Chunking.
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "200"))

# Retrieval.
TOP_K = int(os.getenv("RAG_TOP_K", "4"))

# Input locations (used by ingest.py).
DATA_DIR = os.getenv("RAG_DATA_DIR", "./data")          # PDFs and .csv files
SOURCES_FILE = os.getenv("RAG_SOURCES_FILE", "./sources.txt")  # one URL per line
