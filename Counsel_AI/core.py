import hashlib, io, os, re, sys
try:  # Community Cloud may ship an old SQLite
    __import__("pysqlite3"); sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass
import chromadb
import streamlit as st
from docx import Document
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

@st.cache_resource
def db():
    if os.getenv("CHROMA_API_KEY"):
        return chromadb.CloudClient(api_key=os.getenv("CHROMA_API_KEY"), tenant=os.getenv("CHROMA_TENANT"),
                                    database=os.getenv("CHROMA_DATABASE"))
    return chromadb.PersistentClient(path="chroma_db")

def col(name):
    return db().get_or_create_collection(name)

def save(name, text, meta, size=900):
    """Chunked, de-duplicated write."""
    text = redact(text)
    parts = [text[i:i + size] for i in range(0, len(text), size - 100)]
    docs = {hashlib.sha1(f"{meta}{p}".encode()).hexdigest(): p for p in parts if p.strip()}
    ids = list(docs)
    for i in range(0, len(ids), 100):
        batch = ids[i:i + 100]
        col(name).upsert(ids=batch, documents=[docs[x] for x in batch], metadatas=[meta] * len(batch))

def find(name, query, n=5, where=None):
    r = col(name).query(query_texts=[query], n_results=n, where=where)
    return list(zip(r["documents"][0], r["metadatas"][0]))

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
