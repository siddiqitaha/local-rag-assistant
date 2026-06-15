"""Answer questions strictly from retrieved context, with citations."""
import ollama

from config import LLM_MODEL, TOP_K
from rag.store import query

TEMPLATE = """You are a helpful assistant. Use the following context to answer the question.
If the context does not contain the answer, say you don't know — do not invent facts.
Keep the answer concise.

Context:
{context}

Question: {question}
Answer:"""


def answer(question: str, temperature: float = 0.2, top_k: int = TOP_K) -> tuple[str, list[str]]:
    passages, sources = query(question, top_k=top_k)
    if not passages:
        return "No indexed documents yet — run `python ingest.py` first.", []

    context = "\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(passages))
    prompt = TEMPLATE.format(context=context, question=question)
    resp = ollama.generate(
        model=LLM_MODEL,
        prompt=prompt,
        options={"temperature": temperature},
    )
    # De-duplicate sources, preserve order.
    seen, uniq = set(), []
    for s in sources:
        if s not in seen:
            seen.add(s); uniq.append(s)
    return resp["response"].strip(), uniq
