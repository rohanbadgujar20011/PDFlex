"""Vector store: embeds text locally and keeps / searches it in ChromaDB.

The collection is created once at import time and persisted under data/chroma.
Each chunk has metadata: doc_id, filename, page.
"""
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from config import CHROMA_DIR, EMBED_MODEL

# One persistent client + one collection shared by the whole app.
# Chroma calls the embedding function itself, so add() and query() take plain text.
# Cosine distance: score = 1 - distance (higher means more similar).
_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
_embed = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
_col = _client.get_or_create_collection(
    "documents", embedding_function=_embed, metadata={"hnsw:space": "cosine"}
)


def add_chunks(chunks, on_progress=None) -> int:
    """Embed and store chunks, 64 at a time. Returns how many were stored.

    chunks: iterable of (id, text, metadata). on_progress(done, total) is called after each
    batch so the caller can report live progress.
    """
    chunks = list(chunks)
    total = len(chunks)
    for i in range(0, total, 64):
        batch = chunks[i : i + 64]
        _col.add(
            ids=[c[0] for c in batch],
            documents=[c[1] for c in batch],
            metadatas=[c[2] for c in batch],
        )
        if on_progress:
            on_progress(min(i + len(batch), total), total)
    return total


def query(question: str, k: int, doc_ids: list[str] | None = None):
    """Semantic search: return the `k` chunks closest in meaning to `question`.

    doc_ids optionally restricts the search to specific documents. Returns a list of
    {"text", "metadata", "distance"} ordered best match first, or [] if the store is empty.
    """
    where = None
    if doc_ids:
        where = {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": doc_ids}}
    if _col.count() == 0:
        return []
    res = _col.query(query_texts=[question], n_results=k, where=where)
    return [
        {"text": d, "metadata": m, "distance": dist}
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def list_documents() -> list[dict]:
    """Return one summary per indexed document: doc_id, filename, chunk count, page count.

    Built by grouping chunk metadata (there is no separate documents table). Sorted by filename.
    """
    got = _col.get(include=["metadatas"])
    docs: dict[str, dict] = {}
    for m in got["metadatas"]:
        d = docs.setdefault(m["doc_id"], {"doc_id": m["doc_id"], "filename": m["filename"], "chunks": 0, "pages": 0})
        d["chunks"] += 1
        d["pages"] = max(d["pages"], m["page"])
    return sorted(docs.values(), key=lambda d: d["filename"])


def delete_document(doc_id: str) -> None:
    """Delete every chunk belonging to a document. Safe to call for unknown ids."""
    _col.delete(where={"doc_id": doc_id})
