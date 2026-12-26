"""PDF ingestion: extract text, clean it, split it into chunks, and keep a short overview.

Pure logic with no web or database code, so it is easy to test on its own.
"""
import re
from collections import Counter
from pypdf import PdfReader
from config import CHUNK_SIZE, CHUNK_OVERLAP, UPLOAD_DIR

# Q&A style headings: "Q1.", "Q12:", "Question 3)"
ENTRY_HEADING = re.compile(r"(?m)^(?:Q|Question)\s*\d+\s*[.:)]")
MAX_ENTRY_CHARS = 2000   # a whole entry up to this size stays ONE chunk
OVERVIEW_CHARS = 2500    # how much of the opening text is kept as the document overview


def extract_pages(path) -> list[tuple[int, str]]:
    """Read a PDF with pypdf and return [(page_number, text)] (1-based).

    Pages with no extractable text (e.g. scanned images) are skipped.
    """
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((i, text))
    return pages


def strip_repeated_lines(pages):
    """Remove running headers/footers (e.g. 'My Doc - Page 3') that repeat on most pages.

    Digits are normalised so 'Page 1' and 'Page 2' count as the same line. A line is dropped
    when it appears on at least 60% of pages (minimum 3). Needs 3+ pages to apply.
    """
    if len(pages) < 3:
        return pages
    norm = lambda line: re.sub(r"\d+", "#", line.strip())
    counts = Counter(n for _, t in pages for n in {norm(l) for l in t.splitlines() if l.strip()})
    limit = max(3, int(len(pages) * 0.6))
    noisy = {n for n, c in counts.items() if c >= limit}
    return [
        (p, "\n".join(l for l in t.splitlines() if norm(l) not in noisy).strip())
        for p, t in pages
    ]


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split one block of text into ~`size`-character chunks with `overlap` characters shared.

    Tries to cut at a paragraph break, newline or sentence end in the second half of the
    window so chunks do not stop mid-sentence. Used as the fallback strategy and for long entries.
    """
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if cut > size * 0.5:
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_pages(pages, doc_id: str, filename: str) -> list[tuple[str, str, dict]]:
    """Turn [(page_no, text)] into [(id, text, metadata)] chunks.

    If the document is made of numbered entries (Q1., Q2., ...), each entry becomes
    one chunk so a question always stays together with its answer, even across pages.
    Otherwise falls back to size-based chunking per page.
    """
    pages = [(p, t) for p, t in strip_repeated_lines(pages) if t]
    full, starts = "", []
    for page_no, text in pages:
        starts.append((len(full), page_no))
        full += text + "\n\n"

    def page_at(offset: int) -> int:
        """Page number that contains the given character offset of the joined text."""
        page = starts[0][1]
        for off, p in starts:
            if off <= offset:
                page = p
        return page

    pieces: list[tuple[str, int]] = []  # (text, page)
    cuts = [m.start() for m in ENTRY_HEADING.finditer(full)]
    if len(cuts) >= 3:
        bounds = [0] + cuts + [len(full)]
        for a, b in zip(bounds, bounds[1:]):
            section = full[a:b].strip()
            if not section:
                continue
            page = page_at(a)
            if len(section) <= MAX_ENTRY_CHARS:
                pieces.append((section, page))
            else:
                pieces.extend((c, page) for c in chunk_text(section))
    else:
        for page_no, text in pages:
            pieces.extend((c, page_no) for c in chunk_text(text))

    return [
        (f"{doc_id}:{n}", text, {"doc_id": doc_id, "filename": filename, "page": page})
        for n, (text, page) in enumerate(pieces)
    ]


def pdf_to_chunks(path, doc_id: str, filename: str):
    """Convenience wrapper: extract_pages() then chunk_pages() for one PDF file."""
    return chunk_pages(extract_pages(path), doc_id, filename)


# ---------- document overview (for "what is this PDF about" questions) ----------

def _overview_path(doc_id: str):
    """Path of the cached overview text file for a document."""
    return UPLOAD_DIR / f"{doc_id}.overview.txt"


def save_overview(doc_id: str, pages) -> None:
    """Store the opening ~2500 characters (headers stripped) as the document's overview.

    The overview is always sent to the LLM so broad questions like "what is this PDF about?"
    work, since no single retrieved chunk can answer them.
    """
    text = "\n\n".join(t for _, t in strip_repeated_lines(pages))
    _overview_path(doc_id).write_text(text[:OVERVIEW_CHARS], encoding="utf-8")


def get_overview(doc_id: str) -> str:
    """Return the overview text for a document.

    Built lazily from the stored PDF if the cache file is missing (PDFs indexed before
    overviews existed). Returns "" if neither the file nor the PDF exists.
    """
    path = _overview_path(doc_id)
    if not path.exists():
        pdf = UPLOAD_DIR / f"{doc_id}.pdf"
        if not pdf.exists():
            return ""
        save_overview(doc_id, extract_pages(pdf))
    return path.read_text(encoding="utf-8")
