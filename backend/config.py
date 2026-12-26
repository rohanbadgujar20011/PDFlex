"""Central configuration.

Every setting can be overridden with an environment variable or a line in backend/.env.
This module also creates the data folders on import.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()  # read backend/.env (OPENAI_API_KEY etc.) into the process environment

# Where everything is persisted on disk (default: backend/data)
DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"   # original PDFs + <doc_id>.overview.txt files
CHROMA_DIR = DATA_DIR / "chroma"     # ChromaDB persistent vector store
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# Local sentence-transformers model used to turn text into vectors
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
# OpenAI chat model that writes the final answer
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))      # characters
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))  # characters shared between neighbouring chunks
TOP_K = int(os.getenv("TOP_K", "5"))                    # chunks retrieved per question
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "50"))      # reject uploads larger than this
