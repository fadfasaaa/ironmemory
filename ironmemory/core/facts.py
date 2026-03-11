"""
Facts layer — mem0 self-hosted + ChromaDB local.
All data stored on disk, immune to AI agent changes.
"""
import json
import hashlib
from .._config import get_api_key, LLM_MODEL, EMBED_MODEL, STORAGE, CHROMA_PATH, ensure_dirs

COLLECTION      = "ironmemory_facts"    # mem0 managed
COLLECTION_RAW  = "ironmemory_raw"      # direct ChromaDB (dim 3072)

# Singleton ChromaDB client — avoids "different settings" conflict
_chroma_client = None


def _get_chroma():
    global _chroma_client
    if _chroma_client is None:
        import chromadb
        from chromadb.config import Settings
        ensure_dirs()
        _chroma_client = chromadb.PersistentClient(
            path=CHROMA_PATH,
            settings=Settings(anonymized_telemetry=False),
        )
    return _chroma_client


def _config():
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY missing.\n"
            "Set it with: ironmemory setup\n"
            "Or: export GEMINI_API_KEY=AIza..."
        )
    return {
        "llm": {
            "provider": "gemini",
            "config": {"model": LLM_MODEL, "api_key": api_key},
        },
        "embedder": {
            "provider": "gemini",
            "config": {"model": EMBED_MODEL, "api_key": api_key},
        },
        "vector_store": {
            "provider": "chroma",
            "config": {"collection_name": COLLECTION, "path": CHROMA_PATH},
        },
        "version": "v1.1",
    }


def add_fact(text: str, user_id: str = "ironmemory") -> dict:
    """Save fact via mem0 (with LLM extraction). Used for narrative facts."""
    _get_chroma()  # init singleton before mem0
    from mem0 import Memory
    m = Memory.from_config(_config())
    return m.add(text, user_id=user_id)


def store_raw(text: str, tags: list = None) -> str:
    """
    Store directly in ChromaDB with Gemini embedding — no intermediate LLM.
    Ideal for API keys, credentials, structured data.
    Returns document ID.
    """
    from google import genai

    api_key = get_api_key()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing")

    client = genai.Client(api_key=api_key)
    resp = client.models.embed_content(model=EMBED_MODEL, contents=text)
    vector = list(resp.embeddings[0].values)

    col = _get_chroma().get_or_create_collection(COLLECTION_RAW)
    doc_id = hashlib.md5(text.encode()).hexdigest()[:16]
    meta = {"user_id": "ironmemory", "type": "raw"}
    if tags:
        meta["tags"] = ",".join(tags)

    col.upsert(
        ids=[doc_id],
        documents=[text],
        embeddings=[vector],
        metadatas=[meta],
    )
    return doc_id


def search_facts(query: str, user_id: str = "ironmemory", limit: int = 5) -> list:
    _get_chroma()
    from mem0 import Memory
    m = Memory.from_config(_config())
    r = m.search(query, user_id=user_id, limit=limit)
    return r.get("results", r) if isinstance(r, dict) else (r or [])


def search_raw(query: str, limit: int = 5) -> list:
    """Semantic search in all raw documents. Returns list with scores."""
    from google import genai

    api_key = get_api_key()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing")

    client = genai.Client(api_key=api_key)
    resp = client.models.embed_content(model=EMBED_MODEL, contents=query)
    vector = list(resp.embeddings[0].values)

    col = _get_chroma().get_or_create_collection(COLLECTION_RAW)
    n = min(limit, max(1, col.count()))
    if n == 0:
        return []

    results = col.query(
        query_embeddings=[vector],
        n_results=n,
        include=["documents", "distances"],
    )

    docs  = results.get("documents", [[]])[0]
    dists = results.get("distances", [[]])[0]
    return [
        {"memory": doc, "score": round(1 - dist, 3)}
        for doc, dist in zip(docs, dists)
    ]


def get_all_facts(user_id: str = "ironmemory") -> list:
    from mem0 import Memory
    m = Memory.from_config(_config())
    r = m.get_all(user_id=user_id)
    return r.get("results", r) if isinstance(r, dict) else (r or [])


def count_facts(user_id: str = "ironmemory") -> int:
    try:
        db = _get_chroma()
        n_mem0 = db.get_or_create_collection(COLLECTION).count()
        n_raw  = db.get_or_create_collection(COLLECTION_RAW).count()
        return n_mem0 + n_raw
    except Exception:
        return -1
