
import logging
import time
import uuid

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile

from backend.config import MAX_UPLOAD_MB, UPLOAD_DIR
from backend import ingest, jobs, store


router = APIRouter()
log = logging.getLogger("pdf_rag.documents")


# ---------- background processing ----------

def process_pdf(doc_id: str, path, name: str) -> None:
    """
    Background job:
    extracting -> chunking -> embedding -> storing
    """

    t0 = time.perf_counter()

    log.info("[%s] START processing '%s'", doc_id, name)

    try:

        # STEP 1: Extract PDF text
        jobs.update(doc_id, stage="extracting")

        t = time.perf_counter()

        pages = ingest.extract_pages(path)

        log.info(
            "[%s] STEP 1/3 extracted text from %d page(s) in %.2fs",
            doc_id,
            len(pages),
            time.perf_counter() - t
        )

        if not pages:
            raise ValueError(
                "No extractable text found. OCR is not supported."
            )

        # Save extracted overview
        ingest.save_overview(doc_id, pages)

        jobs.update(
            doc_id,
            stage="chunking",
            pages=max(p for p, _ in pages)
        )

        # STEP 2: Chunking
        t = time.perf_counter()

        chunks = ingest.chunk_pages(pages, doc_id, name)

        log.info(
            "[%s] STEP 2/3 created %d chunks in %.2fs",
            doc_id,
            len(chunks),
            time.perf_counter() - t
        )

        # STEP 3: Embedding and storage
        jobs.update(
            doc_id,
            stage="embedding",
            chunks=len(chunks),
            progress=0.0
        )

        t = time.perf_counter()

        def on_progress(done: int, total: int) -> None:

            jobs.update(
                doc_id,
                progress=done / total
            )

            log.info(
                "[%s] embedded + stored %d/%d chunks",
                doc_id,
                done,
                total
            )

        store.add_chunks(chunks, on_progress)

        log.info(
            "[%s] STEP 3/3 embedded and stored in %.2fs",
            doc_id,
            time.perf_counter() - t
        )

        # Job completed
        jobs.remove(doc_id)

        log.info(
            "[%s] DONE '%s' (%d pages, %d chunks) in %.2fs",
            doc_id,
            name,
            max(p for p, _ in pages),
            len(chunks),
            time.perf_counter() - t0
        )

    except Exception as e:

        log.exception(
            "[%s] FAILED processing '%s': %s",
            doc_id,
            name,
            e
        )

        store.delete_document(doc_id)
        path.unlink(missing_ok=True)

        jobs.update(
            doc_id,
            status="error",
            error=str(e)
        )


# ---------- document APIs ----------

@router.get("/api/documents")
def list_documents():

    in_flight = jobs.active()

    busy = {
        j["doc_id"] for j in in_flight
    }

    done = [
        {**d, "status": "done"}
        for d in store.list_documents()
        if d["doc_id"] not in busy
    ]

    return in_flight + done


@router.post("/api/documents", status_code=202)
async def upload(
    background: BackgroundTasks,
    file: UploadFile = File(...)
):

    name = file.filename or ""

    # Validate extension
    if not name.lower().endswith(".pdf"):

        log.warning(
            "Rejected upload '%s': not a PDF",
            name
        )

        raise HTTPException(
            400,
            "Only PDF files are supported"
        )

    # Read file
    data = await file.read()

    # Validate PDF header
    if not data.startswith(b"%PDF"):

        raise HTTPException(
            400,
            "File is not a valid PDF"
        )

    # Validate size
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:

        raise HTTPException(
            413,
            f"File exceeds {MAX_UPLOAD_MB} MB"
        )

    # Generate document ID
    doc_id = uuid.uuid4().hex[:12]

    # Save PDF
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    path = UPLOAD_DIR / f"{doc_id}.pdf"

    path.write_bytes(data)

    # Create job
    jobs.create(
        doc_id,
        name,
        len(data)
    )

    log.info(
        "[%s] RECEIVED '%s' (%.1f KB)",
        doc_id,
        name,
        len(data) / 1024
    )

    # Register background processing
    background.add_task(
        process_pdf,
        doc_id,
        path,
        name
    )

    return {
        "doc_id": doc_id,
        "filename": name,
        "size": len(data),
        "status": "processing",
        "stage": "saved"
    }


@router.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):

    store.delete_document(doc_id)

    jobs.remove(doc_id)

    (UPLOAD_DIR / f"{doc_id}.pdf").unlink(missing_ok=True)

    (UPLOAD_DIR / f"{doc_id}.overview.txt").unlink(
        missing_ok=True
    )

    log.info("[%s] DELETED document", doc_id)

    return {"ok": True}


@router.post("/api/documents/{doc_id}/reindex", status_code=202)
def reindex_document(
    doc_id: str,
    background: BackgroundTasks
):

    path = UPLOAD_DIR / f"{doc_id}.pdf"

    if not path.exists():

        raise HTTPException(
            404,
            "Original PDF not found"
        )

    known = {
        d["doc_id"]: d["filename"]
        for d in store.list_documents()
    }

    name = known.get(doc_id, path.name)

    # Remove previous index
    store.delete_document(doc_id)

    (UPLOAD_DIR / f"{doc_id}.overview.txt").unlink(
        missing_ok=True
    )

    # Create new job
    jobs.create(
        doc_id,
        name,
        path.stat().st_size
    )

    log.info(
        "[%s] REINDEX requested for '%s'",
        doc_id,
        name
    )

    background.add_task(
        process_pdf,
        doc_id,
        path,
        name
    )

    return {
        "doc_id": doc_id,
        "status": "processing"
    }
