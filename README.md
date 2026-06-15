# Local RAG Document Assistant

Ask questions about your own documents — **fully offline**. A local LLM answers using only the
content you give it, with **citations** back to the source. No API keys, no data leaving your machine.

> Consolidates three earlier experiments of mine (`rag_llama3`, `AI_Rag_Llama2`, `csv_rag`) into one
> clean tool that ingests **PDFs, web pages, and CSVs** through a single pipeline.

## How it works

```
PDFs / URLs / CSVs ─► load + chunk ─► embed (Ollama) ─► ChromaDB ─► retrieve top-k ─► local LLM ─► cited answer
```

- **Embeddings & generation:** [Ollama](https://ollama.com) — `nomic-embed-text` for embeddings,
  `llama3` for answers (both configurable).
- **Vector store:** ChromaDB, persisted locally.
- **Loaders:** LangChain (`PyPDFLoader`, `WebBaseLoader`) + a CSV loader that turns each row into a
  retrievable document.
- **UI:** Gradio chat with a temperature slider.

## Quickstart

```bash
git clone https://github.com/siddiqitaha/local-rag-assistant
cd local-rag-assistant
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) add sources
cp ~/docs/*.pdf data/            # PDFs and CSVs go in ./data
cp sources.example.txt sources.txt   # add web URLs (one per line)

# 2) build the index (pulls the embed model on first run)
python ingest.py

# 3) chat
python app.py
```

A `data/sample.csv` is included so you can try it immediately.

## Configuration

Everything is overridable via environment variables (see [`config.py`](./config.py)):

| Variable | Default | Purpose |
| --- | --- | --- |
| `RAG_LLM_MODEL` | `llama3` | answer model |
| `RAG_EMBED_MODEL` | `nomic-embed-text` | embedding model |
| `RAG_TOP_K` | `4` | chunks retrieved per question |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `1200` / `200` | chunking |

## Layout

```
config.py        # settings
ingest.py        # build the vector store from ./data + ./sources.txt
app.py           # Gradio chat UI
rag/loaders.py   # PDF / web / CSV → documents
rag/store.py     # Ollama embeddings + ChromaDB build/query
rag/chat.py      # prompt + grounded, cited answer
```

## Roadmap

- [ ] Hybrid (keyword + semantic) retrieval and re-ranking
- [ ] Per-source filtering in the UI
- [ ] Evaluation harness (faithfulness / answer relevance)

## License

MIT
