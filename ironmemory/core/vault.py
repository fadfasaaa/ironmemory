"""
Vault — encrypted zone for sensitive data: cards, PINs, passwords, credentials.

Security:
  - Data encrypted with Fernet (AES-128-CBC + HMAC-SHA256) before ChromaDB storage
  - Encryption key auto-generated on first use → ~/.ironmemory/storage/vault/.vault.key
  - Embedding computed on NAME only (not sensitive data) — no data leakage
  - Separate collection 'ironmemory_vault' — isolated from facts and API keys

Requires Pro tier.
"""
import os
import json
import uuid
import stat
from datetime import datetime
from pathlib import Path

from .._config import get_api_key, EMBED_MODEL, STORAGE, CHROMA_PATH, ensure_dirs

VAULT_DIR        = STORAGE / "vault"
KEY_FILE         = VAULT_DIR / ".vault.key"
COLLECTION_VAULT = "ironmemory_vault"


def _load_or_create_key() -> bytes:
    from cryptography.fernet import Fernet
    ensure_dirs()
    VAULT_DIR.mkdir(parents=True, exist_ok=True)

    if KEY_FILE.exists():
        key = KEY_FILE.read_bytes().strip()
        if len(key) == 44:
            return key
        KEY_FILE.unlink()

    key = Fernet.generate_key()
    KEY_FILE.write_bytes(key)
    os.chmod(KEY_FILE, stat.S_IRUSR | stat.S_IWUSR)
    return key


def _get_fernet():
    from cryptography.fernet import Fernet
    return Fernet(_load_or_create_key())


def _get_vault_col():
    import chromadb
    from chromadb.config import Settings
    ensure_dirs()
    db = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(anonymized_telemetry=False),
    )
    return db.get_or_create_collection(COLLECTION_VAULT)


def _embed(text: str) -> list:
    from google import genai
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing")
    client = genai.Client(api_key=api_key)
    resp = client.models.embed_content(model=EMBED_MODEL, contents=text)
    return list(resp.embeddings[0].values)


def vault_add(name: str, data: str, category: str = "general") -> str:
    """
    Save an encrypted sensitive entry.
    Args:
        name:     Descriptive label, e.g. "VISA personal", "Gmail password"
        data:     Sensitive data in plain text: card number, PIN, password, etc.
        category: card / pin / password / account / note (free text)
    Returns:
        entry_id (short UUID)
    """
    from .._license import require_pro
    require_pro("vault")

    f = _get_fernet()
    encrypted = f.encrypt(data.encode()).decode()
    entry_id = uuid.uuid4().hex[:12]
    now = datetime.now().isoformat(timespec="seconds")

    meta = {
        "name": name,
        "category": category,
        "created": now,
        "entry_id": entry_id,
    }

    vector = _embed(name)  # Embedding on NAME only — no data leakage
    col = _get_vault_col()
    col.upsert(
        ids=[entry_id],
        documents=[encrypted],
        embeddings=[vector],
        metadatas=[meta],
    )
    return entry_id


def vault_search(query: str, limit: int = 5) -> list[dict]:
    """
    Semantic search in Vault. Returns decrypted results.
    Returns: list of {"entry_id", "name", "category", "created", "data", "score"}
    """
    from .._license import require_pro
    require_pro("vault")

    col = _get_vault_col()
    if col.count() == 0:
        return []

    vector = _embed(query)
    f = _get_fernet()

    results = col.query(
        query_embeddings=[vector],
        n_results=min(limit, col.count()),
        include=["documents", "distances", "metadatas"],
    )

    docs  = results.get("documents",  [[]])[0]
    dists = results.get("distances",  [[]])[0]
    metas = results.get("metadatas",  [[]])[0]

    out = []
    for doc, dist, meta in zip(docs, dists, metas):
        try:
            decrypted = f.decrypt(doc.encode()).decode()
        except Exception:
            decrypted = "[ERROR: decryption failed — wrong key?]"
        out.append({
            "entry_id": meta.get("entry_id", "?"),
            "name":     meta.get("name", "?"),
            "category": meta.get("category", "?"),
            "created":  meta.get("created", "?"),
            "data":     decrypted,
            "score":    round(1 - dist, 3),
        })
    return out


def vault_list() -> list[dict]:
    """List all Vault entries WITHOUT decrypting sensitive data."""
    from .._license import require_pro
    require_pro("vault")

    col = _get_vault_col()
    if col.count() == 0:
        return []

    result = col.get(include=["metadatas"])
    metas = result.get("metadatas", [])
    ids   = result.get("ids", [])

    out = []
    for i, meta in enumerate(metas):
        out.append({
            "entry_id": meta.get("entry_id", ids[i] if i < len(ids) else "?"),
            "name":     meta.get("name", "?"),
            "category": meta.get("category", "?"),
            "created":  meta.get("created", "?"),
        })
    out.sort(key=lambda x: x["created"], reverse=True)
    return out


def vault_get(entry_id: str):
    """Return a decrypted entry by exact ID."""
    from .._license import require_pro
    require_pro("vault")

    col = _get_vault_col()
    try:
        result = col.get(ids=[entry_id], include=["documents", "metadatas"])
    except Exception:
        return None

    docs  = result.get("documents", [])
    metas = result.get("metadatas", [])
    if not docs:
        return None

    f = _get_fernet()
    try:
        decrypted = f.decrypt(docs[0].encode()).decode()
    except Exception:
        decrypted = "[ERROR: decryption failed]"

    meta = metas[0] if metas else {}
    return {
        "entry_id": meta.get("entry_id", entry_id),
        "name":     meta.get("name", "?"),
        "category": meta.get("category", "?"),
        "created":  meta.get("created", "?"),
        "data":     decrypted,
    }


def vault_delete(entry_id: str) -> bool:
    """Delete a Vault entry. Returns True if successful."""
    from .._license import require_pro
    require_pro("vault")
    col = _get_vault_col()
    try:
        col.delete(ids=[entry_id])
        return True
    except Exception:
        return False


def vault_count() -> int:
    try:
        return _get_vault_col().count()
    except Exception:
        return 0
