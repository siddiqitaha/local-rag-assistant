"""Load documents from three source types — PDFs, web pages, and CSV files —
into a single list of LangChain Documents. Consolidates the PDF / web / CSV
loaders from the original rag_llama3, AI_Rag_Llama2 and csv_rag projects.
"""
import glob
import os

import pandas as pd
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document

from config import CHUNK_SIZE, CHUNK_OVERLAP


def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )


def load_pdfs(data_dir: str) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.pdf"))):
        for page in PyPDFLoader(path).load():
            page.metadata["source"] = os.path.basename(path)
            docs.append(page)
    return docs


def load_csvs(data_dir: str) -> list[Document]:
    """Each CSV row becomes one document (key: value lines), so tabular data is
    retrievable in natural language."""
    docs: list[Document] = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        df = pd.read_csv(path)
        for i, row in df.iterrows():
            text = "\n".join(f"{col}: {row[col]}" for col in df.columns)
            docs.append(Document(page_content=text,
                                 metadata={"source": f"{os.path.basename(path)}#row{i}"}))
    return docs


def load_urls(sources_file: str) -> list[Document]:
    if not os.path.exists(sources_file):
        return []
    with open(sources_file) as fh:
        urls = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]
    if not urls:
        return []
    docs = WebBaseLoader(urls).load()
    for d in docs:
        d.metadata.setdefault("source", d.metadata.get("source", "web"))
    return docs


def load_all(data_dir: str, sources_file: str) -> list[Document]:
    raw = load_pdfs(data_dir) + load_csvs(data_dir) + load_urls(sources_file)
    # CSV rows are already row-sized; only split the long PDF/web docs.
    splitter = _splitter()
    chunks: list[Document] = []
    for d in raw:
        if d.metadata.get("source", "").find("#row") != -1:
            chunks.append(d)
        else:
            chunks.extend(splitter.split_documents([d]))
    return chunks
