"""Question answering: retrieve relevant chunks, build a prompt, ask OpenAI, return answer + sources."""
import logging
import os
import time
from backend import ingest
from openai import OpenAI
from config import OPENAI_MODEL, TOP_K
import ingest, store

# Instructions given to the LLM on every request
SYSTEM = (
    "You are a helpful assistant answering questions about the user's PDF documents. "
    "You get (a) a short 'Document overview' with the opening text of each relevant document and "
    "(b) numbered excerpts retrieved for the question. "
    "Answer the user's question directly in your own words - do not just repeat the question or paste the excerpt. "
    "Be concise but complete, and use the document's own facts. "
    "Cite excerpts inline like [1], [2]. "
    "For general questions such as 'what is this document about', summarise using the overview and excerpts. "
    "Only say the information is not in the documents if neither the overview nor the excerpts help."
)

log = logging.getLogger("pdf_rag.rag")
_client: OpenAI | None = None


def _openai() -> OpenAI:
    """Return the shared OpenAI client, creating it on first use.

    Raises RuntimeError if OPENAI_API_KEY is missing so the API can return a clear message.
    """
    global _client
    if _client is None:
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set (see backend/.env.example)")
        _client = OpenAI()
    return _client


def answer(question: str, doc_ids: list[str] | None = None, history: list[dict] | None = None):
    """Answer a question from the indexed PDFs (the whole RAG flow).

    1. Retrieve the TOP_K most similar chunks (optionally limited to doc_ids).
    2. Build the prompt: document overview + numbered excerpts + the question, preceded by
       the last 6 chat messages for follow-up questions.
    3. Ask the OpenAI model and return {"answer": str, "sources": [...]} where each source has
       index, filename, page, snippet and score so the UI can show citations.
    """
    t0 = time.perf_counter()
    log.info("ASK question=%r scope=%s", question[:120], doc_ids or "all documents")
    hits = store.query(question, TOP_K, doc_ids)
    log.info("ASK retrieved %d chunk(s) in %.2fs: %s", len(hits), time.perf_counter() - t0,
             [(h["metadata"]["filename"], h["metadata"]["page"], round(1 - h["distance"], 2)) for h in hits])
    if not hits:
        return {"answer": "No documents have been indexed yet.", "sources": []}

    # Numbered excerpts: the model cites them as [1], [2] ...
    context = "\n\n".join(
        f"[{i}] ({h['metadata']['filename']}, p.{h['metadata']['page']})\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    )
    # Overview of up to 3 documents that appear in the results (for broad questions)
    doc_order = list(dict.fromkeys(h["metadata"]["doc_id"] for h in hits))[:3]
    overview = "\n\n".join(
        f"[{next(h['metadata']['filename'] for h in hits if h['metadata']['doc_id'] == d)}]\n{ingest.get_overview(d)}"
        for d in doc_order
    )
    messages = [{"role": "system", "content": SYSTEM}]
    messages += (history or [])[-6:]
    messages.append({"role": "user", "content": f"Document overview:\n{overview}\n\nRetrieved excerpts:\n{context}\n\nQuestion: {question}"})

    t1 = time.perf_counter()
    resp = _openai().chat.completions.create(model=OPENAI_MODEL, messages=messages, temperature=0.1)
    log.info("ASK LLM (%s) answered in %.2fs, total %.2fs", OPENAI_MODEL, time.perf_counter() - t1, time.perf_counter() - t0)
    return {
        "answer": resp.choices[0].message.content,
        "sources": [
            {
                "index": i,
                "filename": h["metadata"]["filename"],
                "page": h["metadata"]["page"],
                "snippet": h["text"][:300],
                "score": round(1 - h["distance"], 3),
            }
            for i, h in enumerate(hits, start=1)
        ],
    }
