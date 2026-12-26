
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routers.documents import router as documents_router
from backend.routers.search import router as search_router
from backend.routers.ask import router as ask_router


# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)

log = logging.getLogger("pdf_rag.api")


# FastAPI application
app = FastAPI(
    title="PDF RAG",
    description="PDFlex - PDF-based RAG application",
    version="1.0.0"
)


# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Register API routers
app.include_router(documents_router)
app.include_router(search_router)
app.include_router(ask_router)


@app.get("/api/health")
def health():
    return {"status": "ok"}
