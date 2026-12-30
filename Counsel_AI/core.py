import hashlib, io, os, re, sys
try:  # Community Cloud may ship an old SQLite
    __import__("pysqlite3"); sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass
import streamlit as st
from docx import Document
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

_SECRET_ENV = ("DEEPSEEK_API_KEY", "TAVILY_API_KEY", "CHROMA_API_KEY")

def clean_detail(exc):
    text = str(exc) or exc.__class__.__name__
    for name in _SECRET_ENV:
        value = os.getenv(name)
        if value:
            text = text.replace(value, f"[{name}]")
    text = re.sub(r"(?i)(api[_-]?key|token|authorization|bearer)\s*[:=]\s*\S+", r"\1=[redacted]", text)
    return text[:4000]

class ChromaUnavailable(RuntimeError):
    """ChromaDB could not load, connect, or complete a storage operation."""
    def __init__(self, stage, detail):
        self.stage = stage
        self.detail = clean_detail(detail)
        super().__init__(f"ChromaDB {stage} failed: {self.detail}")

def _attempt(stage, label, fn):
    try:
        return fn()
    except ChromaUnavailable:
        raise
    except Exception as exc:
        raise ChromaUnavailable(stage, f"{label}: {exc}") from exc

@st.cache_resource
def db():
    try:
        import chromadb
    except Exception as exc:
        raise ChromaUnavailable("import", f"could not import chromadb: {exc}") from exc
    backend = "Chroma Cloud" if os.getenv("CHROMA_API_KEY") else "local Chroma database"
    try:
        if os.getenv("CHROMA_API_KEY"):
            return chromadb.CloudClient(api_key=os.getenv("CHROMA_API_KEY"), tenant=os.getenv("CHROMA_TENANT"),
                                        database=os.getenv("CHROMA_DATABASE"))
        return chromadb.PersistentClient(path="chroma_db")
    except Exception as exc:
        raise ChromaUnavailable("connect", f"{backend}: {exc}") from exc

def col(name):
    return _attempt("collection", f"collection '{name}'", lambda: db().get_or_create_collection(name))

def save(name, text, meta, size=900):
    """Chunked, de-duplicated write."""
    text = redact(text)
    parts = [text[i:i + size] for i in range(0, len(text), size - 100)]
    docs = {hashlib.sha1(f"{meta}{p}".encode()).hexdigest(): p for p in parts if p.strip()}
    ids = list(docs)
    for i in range(0, len(ids), 100):
        batch = ids[i:i + 100]
        _attempt("write", f"collection '{name}'", lambda: col(name).upsert(
            ids=batch, documents=[docs[x] for x in batch], metadatas=[meta] * len(batch)))

def find(name, query, n=5, where=None):
    r = _attempt("query", f"collection '{name}'",
                 lambda: col(name).query(query_texts=[query], n_results=n, where=where))
    return list(zip(r["documents"][0], r["metadatas"][0]))

def all_docs(name):
    r = _attempt("query", f"collection '{name}'", lambda: col(name).get())
    return r["documents"], r["metadatas"]

def upsert(name, ids, documents, metadatas):
    _attempt("write", f"collection '{name}'",
             lambda: col(name).upsert(ids=ids, documents=documents, metadatas=metadatas))

def delete(name, where=None, ids=None):
    fn = (lambda: col(name).delete(ids=ids)) if ids is not None else (lambda: col(name).delete(where=where))
    _attempt("write", f"collection '{name}'", fn)

def health():
    """Startup check. Returns None when ChromaDB is usable, else the ChromaUnavailable error."""
    try:
        db()
        _attempt("health", "collection 'personas'", lambda: col("personas").count())
    except ChromaUnavailable as exc:
        return exc
    return None

def clear_cache():
    try:
        db.clear()
    except Exception:
        pass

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
