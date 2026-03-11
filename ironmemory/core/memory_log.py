"""
MemoryLog — classification journal stored in ChromaDB.

Each added entry is logged with:
  - snippet (first 300 chars) + Gemini embedding (dim 3072)
  - category_ai: category proposed by classifier
  - category_final: actually saved category (after manual override)
  - store_as: storage layer used
  - confirmed: True if category_ai == category_final
  - timestamp: ISO 8601
"""
import uuid
from datetime import datetime, timezone
from typing import TypedDict

import chromadb
from chromadb import Settings

from .._config import CHROMA_PATH, EMBED_MODEL, get_api_key, ensure_dirs

_client = None
_col = None


def _embed(text: str) -> list[float]:
    from google import genai
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing")
    client = genai.Client(api_key=api_key)
    resp = client.models.embed_content(model=EMBED_MODEL, contents=text)
    return resp.embeddings[0].values


def _get_collection():
    global _client, _col
    if _col is not None:
        return _col
    ensure_dirs()
    _client = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(anonymized_telemetry=False),
    )
    _col = _client.get_or_create_collection(
        name="ironmemory_clf_log",
        metadata={"hnsw:space": "cosine", "hnsw:construction_ef": 100},
    )
    return _col


class LogEntry(TypedDict):
    entry_id: str
    snippet: str
    category_ai: str
    category_final: str
    store_as: str
    confirmed: bool
    timestamp: str


def log_classification(
    snippet: str,
    category_ai: str,
    category_final: str,
    store_as: str,
    confirmed: bool,
) -> str:
    """Log a classification with semantic embedding. Returns entry_id."""
    col = _get_collection()
    entry_id = str(uuid.uuid4())
    ts = datetime.now(timezone.utc).isoformat()
    text = snippet[:300]

    meta = {
        "category_ai":    category_ai,
        "category_final": category_final,
        "store_as":       store_as,
        "confirmed":      "true" if confirmed else "false",
        "timestamp":      ts,
    }

    try:
        embedding = _embed(text)
        col.add(ids=[entry_id], documents=[text], embeddings=[embedding], metadatas=[meta])
    except Exception:
        # Fallback without vector — store metadata only
        col.add(ids=[entry_id], documents=[text], metadatas=[meta])
    return entry_id


def get_similar_past(text: str, limit: int = 3) -> list[LogEntry]:
    """
    Find semantically similar confirmed past classifications.
    Fallback to most recent if not enough confirmed entries.
    """
    col = _get_collection()
    total = col.count()
    if total == 0:
        return []

    try:
        embedding = _embed(text[:300])
        results = col.query(
            query_embeddings=[embedding],
            n_results=min(limit * 3, max(1, total)),
            where={"confirmed": "true"},
            include=["documents", "metadatas", "distances"],
        )
        docs  = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        ids   = (results.get("ids") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]
    except Exception:
        results = col.get(
            where={"confirmed": "true"},
            limit=min(limit, max(1, total)),
            include=["documents", "metadatas"],
        )
        docs  = results.get("documents") or []
        metas = results.get("metadatas") or []
        ids   = results.get("ids") or []
        dists = [0.0] * len(ids)

    entries: list[LogEntry] = []
    for eid, doc, meta, dist in zip(ids, docs, metas, dists):
        entries.append(LogEntry(
            entry_id=eid,
            snippet=doc,
            category_ai=meta.get("category_ai", ""),
            category_final=meta.get("category_final", ""),
            store_as=meta.get("store_as", ""),
            confirmed=meta.get("confirmed") == "true",
            timestamp=meta.get("timestamp", ""),
        ))
    return entries[:limit]


def correct_last(new_category: str) -> bool:
    """Correct the category of the most recent classification. Returns True if successful."""
    col = _get_collection()
    total = col.count()
    if total == 0:
        return False

    results = col.get(limit=min(50, total), include=["metadatas"])
    ids   = results.get("ids") or []
    metas = results.get("metadatas") or []
    if not ids:
        return False

    entries = list(zip(ids, metas))
    entries.sort(key=lambda x: x[1].get("timestamp", ""), reverse=True)
    last_id, last_meta = entries[0]

    last_meta["category_final"] = new_category
    last_meta["confirmed"] = "false"  # manually corrected, not auto-confirmed
    col.update(ids=[last_id], metadatas=[last_meta])
    return True


def get_recent(limit: int = 20) -> list[LogEntry]:
    """Return the last `limit` classifications."""
    col = _get_collection()
    total = col.count()
    if total == 0:
        return []

    results = col.get(limit=min(limit, total), include=["documents", "metadatas"])
    entries: list[LogEntry] = []
    docs  = results.get("documents") or []
    metas = results.get("metadatas") or []
    ids   = results.get("ids") or []

    for eid, doc, meta in zip(ids, docs, metas):
        entries.append(LogEntry(
            entry_id=eid,
            snippet=doc,
            category_ai=meta.get("category_ai", ""),
            category_final=meta.get("category_final", ""),
            store_as=meta.get("store_as", ""),
            confirmed=meta.get("confirmed") == "true",
            timestamp=meta.get("timestamp", ""),
        ))

    entries.sort(key=lambda e: e["timestamp"], reverse=True)
    return entries[:limit]


def count_log() -> int:
    try:
        return _get_collection().count()
    except Exception:
        return 0
