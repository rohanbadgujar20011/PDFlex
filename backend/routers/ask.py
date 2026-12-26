
import logging

from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool

from backend.models.ask import AskRequest
from backend import rag


router = APIRouter()
log = logging.getLogger("pdf_rag.ask")


@router.post("/api/ask")
async def ask(req: AskRequest):

    question = req.question.strip()

    if not question:

        raise HTTPException(
            400,
            "Question is empty"
        )

    # Convert Pydantic models into dictionaries
    history = [
        message.model_dump()
        for message in req.history or []
    ]

    try:

        result = await run_in_threadpool(
            rag.answer,
            question,
            req.doc_ids,
            history
        )

        return result

    except RuntimeError as e:

        log.error("ASK failed: %s", e)

        raise HTTPException(
            503,
            str(e)
        )

    except Exception as e:

        log.exception("ASK failed")

        raise HTTPException(
            502,
            f"LLM request failed: {e}"
        )
