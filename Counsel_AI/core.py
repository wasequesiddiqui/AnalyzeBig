import io, re
from docx import Document
from pypdf import PdfReader
import qdrant_store
from qdrant_store import (StorageUnavailable, all_docs, clear_cache, clean_detail, delete,
                          find, health, upsert)

def save(name, text, meta, size=900):
    """Chunked, de-duplicated write."""
    qdrant_store.save(name, redact(text), meta, size)

def redact(t):
    parts = re.split(r"(https?://[^\s\"']+)", t)  # leave links intact: they often hold long numbers
    parts[::2] = [mask(p) for p in parts[::2]]
    return "".join(parts)

def mask(t):
    for pat, tag in [(r"\b[A-Z]{5}\d{4}[A-Z]\b", "[PAN]"), (r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}([\s-]?\d{4})?(?!\d)", "[AADHAAR/CARD]"),
                     (r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]"), (r"(?<!\d)(\+91[\s-]?)?[6-9]\d{9}(?!\d)", "[PHONE]"),
                     (r"(?<!\d)\d{9,18}(?!\d)", "[ACCOUNT]")]:
        t = re.sub(pat, tag, t)
    return t

def read_file(f):
    name, data = f.name.lower(), io.BytesIO(f.getvalue())
    if name.endswith(".pdf"):
        return "\n".join(f"[page {i}]\n{p.extract_text() or '(no text: needs OCR)'}"
                         for i, p in enumerate(PdfReader(data).pages, 1))
    if name.endswith(".docx"):
        d = Document(data)
        return "\n".join([p.text for p in d.paragraphs] + [c.text for t in d.tables for r in t.rows for c in r.cells])
    return data.read().decode("utf-8", errors="ignore")

def to_docx(text):
    d = Document()
    for line in text.splitlines():
        d.add_paragraph(line.lstrip("# ").replace("**", ""))
    buf = io.BytesIO(); d.save(buf)
    return buf.getvalue()
