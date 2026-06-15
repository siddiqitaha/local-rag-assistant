#!/usr/bin/env python3
"""Build the vector store from everything in ./data (PDFs, CSVs) and ./sources.txt (URLs)."""
import os

from config import DATA_DIR, SOURCES_FILE, EMBED_MODEL
from rag.loaders import load_all
from rag import store


def main() -> None:
    # Make sure the embedding model is available locally.
    os.system(f"ollama pull {EMBED_MODEL}")

    print(f"Loading from {DATA_DIR} and {SOURCES_FILE} ...")
    docs = load_all(DATA_DIR, SOURCES_FILE)
    if not docs:
        print("No documents found. Add PDFs/CSVs to ./data or URLs to ./sources.txt.")
        return

    print(f"Embedding {len(docs)} chunks into the vector store ...")
    count = store.build(docs)
    print(f"Done. Indexed {count} chunks → {store.PERSIST_DIR}")


if __name__ == "__main__":
    main()
