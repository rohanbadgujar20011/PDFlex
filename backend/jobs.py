"""In-memory tracking of PDFs that are still being processed (or failed).

The UI polls GET /api/documents to show live progress, which reads from here. Finished
documents are removed from this registry because they then live in the vector store.
State is lost on restart, which is fine: only in-flight work is tracked.
"""
import threading
import time

_lock = threading.Lock()  # processing runs in worker threads, so guard the dict
_jobs: dict[str, dict] = {}


def create(doc_id: str, filename: str, size: int) -> None:
    """Register a new job in the first stage ("saved") with 0% progress."""
    with _lock:
        _jobs[doc_id] = {
            "doc_id": doc_id, "filename": filename, "size": size,
            "status": "processing", "stage": "saved", "progress": 0.0,
            "chunks": 0, "pages": 0, "error": None, "started": time.time(),
        }


def update(doc_id: str, **fields) -> None:
    """Change fields of a job (stage, progress, chunks, pages, status, error). Unknown ids are ignored."""
    with _lock:
        if doc_id in _jobs:
            _jobs[doc_id].update(fields)


def remove(doc_id: str) -> None:
    """Forget a job: called when processing succeeds or the document is deleted."""
    with _lock:
        _jobs.pop(doc_id, None)


def active() -> list[dict]:
    """Return copies of all tracked jobs (processing or failed) for the document list."""
    with _lock:
        return [dict(j) for j in _jobs.values()]
