
from fastapi import APIRouter, Query
from starlette.concurrency import run_in_threadpool

from backend.config import TOP_K
from backend import store


router = APIRouter()


@router.get("/api/search")
async def search(
    q: str = Query(..., min_length=1),
    k: int = TOP_K,
    doc_id: str | None = None
):

    hits = await run_in_threadpool(
        store.query,
        q,
        k,
        [doc_id] if doc_id else None
    )

    return [
        {
            "filename": h["metadata"]["filename"],
            "page": h["metadata"]["page"],
            "score": round(1 - h["distance"], 3),
            "text": h["text"]
        }
        for h in hits
    ]
