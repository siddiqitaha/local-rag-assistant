#!/usr/bin/env python3
"""Gradio chat UI over the local RAG pipeline."""
import gradio as gr

from rag.chat import answer


def respond(question, temperature):
    if not question or not question.strip():
        return "Ask a question about your documents."
    text, sources = answer(question, temperature=float(temperature))
    if sources:
        text += "\n\n— Sources: " + ", ".join(sources)
    return text


demo = gr.Interface(
    fn=respond,
    inputs=[
        gr.Textbox(lines=2, placeholder="Ask a question about your documents…", label="Question"),
        gr.Slider(minimum=0.0, maximum=1.0, value=0.2, step=0.1, label="Temperature"),
    ],
    outputs=gr.Textbox(label="Answer", lines=8),
    title="Local RAG Assistant",
    description="Offline document Q&A — answers come only from your indexed documents, with sources. "
                "Run `python ingest.py` first to build the index.",
    theme="soft",
)

if __name__ == "__main__":
    # Local-only by default. Set share=True if you want a temporary public link.
    demo.launch(inbrowser=True)
