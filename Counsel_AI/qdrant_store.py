"""Qdrant Cloud storage: connection, collection setup and hybrid search."""
import hashlib, os, re, uuid
from dotenv import load_dotenv

load_dotenv()

COLLECTION = "legal_council_decision_repo"
DENSE, SPARSE = "dense", "sparse"
DENSE_SIZE = 384  # sentence-transformers/all-MiniLM-L6-v2 and intfloat/multilingual-e5-small
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SPARSE_MODEL = "Qdrant/bm25"
PAYLOAD_INDEXES = ("store", "kind", "matter", "persona", "mode", "url", "date")
_ENDPOINT_ENV = ("QDRANT_ENDPOINT", "QDRANT_CLUSTER_EP", "QUADRANT_ENDPOINT", "QUADRANT_CLUSTER_EP")
_API_KEY_ENV = ("QDRANT_API_KEY", "QUADRANT_API_KEY")
_SECRET_ENV = ("DEEPSEEK_API_KEY", "TAVILY_API_KEY", "QDRANT_API_KEY", "QUADRANT_API_KEY")
_INTERNAL = ("store", "key", "text")

def clean_detail(exc):
    text = str(exc) or exc.__class__.__name__
    for name in _SECRET_ENV:
        value = os.getenv(name)
        if value:
            text = text.replace(value, f"[{name}]")
    text = re.sub(r"(?i)(api[_-]?key|token|authorization|bearer)\s*[:=]\s*\S+", r"\1=[redacted]", text)
    return text[:4000]

class StorageUnavailable(RuntimeError):
    """Qdrant Cloud could not connect or complete a storage operation."""
    def __init__(self, stage, detail):
        self.stage = stage
        self.detail = clean_detail(detail)
        super().__init__(f"Qdrant {stage} failed: {self.detail}")

def _attempt(stage, label, fn):
    try:
        return fn()
    except StorageUnavailable:
        raise
    except Exception as exc:
        raise StorageUnavailable(stage, f"{label}: {exc}") from exc

def _sdk():
    try:
        from qdrant_client import QdrantClient, models
    except Exception as exc:
        raise StorageUnavailable("import", f"could not import qdrant_client: {exc}") from exc
    return QdrantClient, models

def dense_model():
    return (os.getenv("QDRANT_DENSE_MODEL") or DENSE_MODEL).strip()

def _first_env(names):
    for name in names:
        value = (os.getenv(name) or "").strip()
        if value:
            return value
    return ""

def settings():
    endpoint = _first_env(_ENDPOINT_ENV).rstrip("/")
    key = _first_env(_API_KEY_ENV)
    name = (os.getenv("QDRANT_COLLECTION") or COLLECTION).strip()
    if not endpoint or not key:
        raise StorageUnavailable("connect", "set QDRANT_CLUSTER_EP (or QDRANT_ENDPOINT) and QDRANT_API_KEY")
    return endpoint, key, name

_client = None
_ready_done = False

def client():
    global _client
    if _client is None:
        QdrantClient, _ = _sdk()
        endpoint, key, _ = settings()
        try:
            # crewai pins qdrant-client 1.14 while the cluster runs server 1.20; the typed calls used
            # here parse fine and inference goes through _rest, so skip the version warning.
            _client = QdrantClient(url=endpoint, api_key=key, cloud_inference=True, timeout=60,
                                   check_compatibility=False)
        except Exception as exc:
            raise StorageUnavailable("connect", f"Qdrant Cloud: {exc}") from exc
    return _client

def _create_params(models):
    return dict(
        vectors_config={DENSE: models.VectorParams(size=DENSE_SIZE, distance=models.Distance.COSINE, on_disk=False)},
        sparse_vectors_config={SPARSE: models.SparseVectorParams(
            index=models.SparseIndexParams(on_disk=True), modifier=models.Modifier.IDF)},
        on_disk_payload=True,
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128),
    )

def _validate(info, name):
    params = info.config.params
    vectors = params.vectors if isinstance(params.vectors, dict) else {}
    sparse = params.sparse_vectors or {}
    problems = []
    dense = vectors.get(DENSE)
    if dense is None:
        problems.append(f"no dense vector '{DENSE}' (found {sorted(vectors) or 'none'})")
    elif dense.size != DENSE_SIZE:
        problems.append(f"dense vector '{DENSE}' has size {dense.size}, expected {DENSE_SIZE} for {dense_model()}")
    if SPARSE not in sparse:
        problems.append(f"no sparse vector '{SPARSE}'")
    if problems:
        raise StorageUnavailable("collection", f"collection '{name}': " + "; ".join(problems) +
                                 ". Run 'python qdrant_store.py --recreate' while it is still empty.")

def ensure_collection(recreate=False, force=False):
    """Create the collection and payload indexes when missing; refuse incompatible layouts."""
    _, models = _sdk()
    name = settings()[2]
    c = client()
    exists = _attempt("collection", f"collection '{name}'", lambda: c.collection_exists(name))
    if exists and recreate:
        count = _attempt("collection", f"collection '{name}'", lambda: c.count(name, exact=True).count)
        if count and not force:
            raise StorageUnavailable("collection", f"collection '{name}' holds {count} points; refusing to recreate")
        _attempt("collection", f"collection '{name}'", lambda: c.delete_collection(name))
        exists = False
    if not exists:
        _attempt("collection", f"collection '{name}'", lambda: c.create_collection(name, **_create_params(models)))
    info = _attempt("collection", f"collection '{name}'", lambda: c.get_collection(name))
    _validate(info, name)
    indexed = set((info.payload_schema or {}).keys())
    for field in PAYLOAD_INDEXES:
        if field not in indexed:
            _attempt("index", f"index '{field}' on '{name}'",
                     lambda f=field: c.create_payload_index(name, f, field_schema=models.PayloadSchemaType.KEYWORD))
    return name

def _ready():
    global _ready_done
    if not _ready_done:
        ensure_collection()
        _ready_done = True
    return True

def clear_cache():
    global _client, _ready_done
    _client = None
    _ready_done = False

def _point_id(store, key):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"counsel:{store}:{key}"))

def _meta(payload):
    return {k: v for k, v in (payload or {}).items() if k not in _INTERNAL}

def _rest(stage, method, path, payload=None, params=None):
    """Inference replies carry an inference-only usage object that qdrant-client 1.14 cannot parse,
    so server-side embedding calls go through the REST API directly."""
    def call():
        import httpx
        endpoint, key, _ = settings()
        response = httpx.request(method, f"{endpoint}{path}", headers={"api-key": key},
                                 json=payload, params=params, timeout=60)
        if response.status_code >= 400:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
        return response.json()
    return _attempt(stage, f"Qdrant {method} {path}", call)

def _point(store, key, text, meta):
    payload = {**{k: v for k, v in (meta or {}).items() if v is not None}, "store": store, "key": key, "text": text}
    vector = {DENSE: {"text": text, "model": dense_model()}, SPARSE: {"text": text, "model": SPARSE_MODEL}}
    return {"id": _point_id(store, key), "vector": vector, "payload": payload}

def _matches(fields):
    return [{"key": k, "match": {"value": v}} for k, v in fields.items() if v is not None]

def _conditions(models, fields):
    must = [models.FieldCondition(key=item["key"], match=models.MatchValue(value=item["match"]["value"]))
            for item in _matches(fields)]
    return models.Filter(must=must) if must else None

def _upsert(points):
    name = settings()[2]
    _rest("write", "PUT", f"/collections/{name}/points", {"points": points}, {"wait": "true"})

def save(store, text, meta, size=900):
    """Chunked, de-duplicated write."""
    _ready()
    parts = [text[i:i + size] for i in range(0, len(text), size - 100)]
    docs = {hashlib.sha1(f"{meta}{p}".encode()).hexdigest(): p for p in parts if p.strip()}
    keys = list(docs)
    for i in range(0, len(keys), 100):
        _upsert([_point(store, key, docs[key], meta) for key in keys[i:i + 100]])

def upsert(store, ids, documents, metadatas):
    _ready()
    _upsert([_point(store, str(key), text, meta) for key, text, meta in zip(ids, documents, metadatas)])

def delete(store, where=None, ids=None):
    _, models = _sdk()
    _ready()
    c = client()
    name = settings()[2]
    if ids is not None:
        selector = models.PointIdsList(points=[_point_id(store, str(key)) for key in ids])
    else:
        selector = models.FilterSelector(filter=_conditions(models, {"store": store, **(where or {})}))
    _attempt("write", f"collection '{name}'", lambda: c.delete(collection_name=name, points_selector=selector, wait=True))

def all_docs(store):
    _, models = _sdk()
    _ready()
    c = client()
    name = settings()[2]
    condition = _conditions(models, {"store": store})
    documents, metadatas, offset = [], [], None
    while True:
        page = _attempt("query", f"collection '{name}'", lambda: c.scroll(
            collection_name=name, scroll_filter=condition, limit=256, offset=offset,
            with_payload=True, with_vectors=False))
        points, offset = page
        documents += [p.payload.get("text", "") for p in points]
        metadatas += [_meta(p.payload) for p in points]
        if offset is None:
            return documents, metadatas

def hybrid_search(query, filters=None, limit=5):
    name = settings()[2]
    prefetch_limit = max(limit, 10)
    body = {"prefetch": [{"query": {"text": query, "model": dense_model()}, "using": DENSE, "limit": prefetch_limit},
                         {"query": {"text": query, "model": SPARSE_MODEL}, "using": SPARSE, "limit": prefetch_limit}],
            "query": {"fusion": "rrf"}, "limit": limit, "with_payload": True}
    matches = _matches(filters or {})
    if matches:
        body["filter"] = {"must": matches}
    result = _rest("query", "POST", f"/collections/{name}/points/query", body)
    return [(point.get("payload") or {}, point.get("score")) for point in result.get("result", {}).get("points", [])]

def find(store, query, n=5, where=None):
    _ready()
    hits = hybrid_search(query, {"store": store, **(where or {})}, n)
    return [(payload.get("text", ""), _meta(payload)) for payload, _score in hits]

def health():
    """Startup check. Returns None when Qdrant is usable, else the StorageUnavailable error."""
    try:
        _ready()
        name = settings()[2]
        _attempt("health", f"collection '{name}'", lambda: client().count(collection_name=name, exact=False))
    except StorageUnavailable as exc:
        return exc
    return None

def report():
    _, _, name = settings()
    c = client()
    version = c.info().version
    info = c.get_collection(name)
    params = info.config.params
    dense = (params.vectors or {}).get(DENSE) if isinstance(params.vectors, dict) else None
    sparse = (params.sparse_vectors or {}).get(SPARSE)
    strict = getattr(info.config, "strict_mode_config", None)
    return {
        "endpoint": settings()[0].split("//")[-1].split("/")[0],
        "server": version,
        "collection": name,
        "status": getattr(info.status, "value", str(info.status)),
        "points": c.count(collection_name=name, exact=True).count,
        "dense": {"name": DENSE, "size": getattr(dense, "size", None),
                  "distance": getattr(getattr(dense, "distance", None), "value", None), "model": dense_model()},
        "sparse": {"name": SPARSE, "modifier": getattr(getattr(sparse, "modifier", None), "value", None),
                   "model": SPARSE_MODEL, "present": sparse is not None},
        "on_disk_payload": params.on_disk_payload,
        "payload_indexes": sorted((info.payload_schema or {}).keys()),
        "strict_mode": bool(getattr(strict, "enabled", False)),
    }

if __name__ == "__main__":
    import argparse, json
    parser = argparse.ArgumentParser(description="Qdrant collection settings")
    parser.add_argument("--recreate", action="store_true", help="drop and recreate the collection (refuses if it holds points)")
    parser.add_argument("--force", action="store_true", help="recreate even when points exist")
    args = parser.parse_args()
    if args.recreate:
        print("recreated:", ensure_collection(recreate=True, force=args.force))
    print(json.dumps(report(), indent=2))
