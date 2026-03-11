"""
IronMemory License Manager — Free / Pro tier enforcement.

Free tier:
  - Max 100 memories (facts + raw combined)
  - No vault (encrypted storage)
  - No semantic search (ChromaDB/Gemini embeddings)
  - No knowledge graph (LightRAG)
  - Basic heuristic classifier only (no Ollama)

Pro tier (activated with LemonSqueezy license key):
  - Unlimited memories
  - Full vault (Fernet AES-128 encrypted)
  - Full semantic search (3072-dim Gemini embeddings)
  - Knowledge graph (LightRAG)
  - AI classifier (qwen2.5:7b via Ollama)
  - Priority support
"""
import json
import os
import urllib.request
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

from ._config import LICENSE_FILE, IRONMEMORY_DIR

FREE_MEMORY_LIMIT = 100
LEMON_STORE_ID   = None   # set via env IRONMEMORY_LEMON_STORE_ID or hardcoded at build
LEMON_API_URL    = "https://api.lemonsqueezy.com/v1/licenses/validate"

# Cache in memory to avoid repeated disk/network reads
_cache: dict = {}


def _read_license_file() -> dict:
    if LICENSE_FILE.exists():
        try:
            return json.loads(LICENSE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _save_license_file(data: dict):
    LICENSE_FILE.parent.mkdir(parents=True, exist_ok=True)
    LICENSE_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    # Restrict permissions: owner read/write only
    try:
        import stat
        os.chmod(LICENSE_FILE, stat.S_IRUSR | stat.S_IWUSR)
    except Exception:
        pass


def activate(license_key: str, instance_name: str = "ironmemory") -> dict:
    """
    Activate a LemonSqueezy license key.
    Returns {"ok": bool, "tier": "pro"|"free", "message": str}
    """
    try:
        payload = json.dumps({
            "license_key": license_key,
            "instance_name": instance_name,
        }).encode()

        req = urllib.request.Request(
            "https://api.lemonsqueezy.com/v1/licenses/activate",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())

        if data.get("activated"):
            license_data = {
                "key": license_key,
                "instance_id": data.get("instance", {}).get("id", ""),
                "tier": "pro",
                "activated_at": datetime.now(timezone.utc).isoformat(),
                "valid": True,
            }
            _save_license_file(license_data)
            _cache.clear()
            return {"ok": True, "tier": "pro", "message": "✅ IronMemory Pro activated!"}
        else:
            return {"ok": False, "tier": "free", "message": data.get("error", "Invalid key")}
    except Exception as e:
        return {"ok": False, "tier": "free", "message": f"Activation failed: {e}"}


def validate() -> dict:
    """
    Validate current license.
    Returns {"tier": "pro"|"free", "valid": bool, "key": str|None}
    """
    global _cache
    if _cache:
        return _cache

    data = _read_license_file()
    if not data or not data.get("key"):
        _cache = {"tier": "free", "valid": False, "key": None}
        return _cache

    # Quick check: if we validated recently (< 24h), trust cached result
    activated_at = data.get("activated_at", "")
    if activated_at:
        try:
            age = datetime.now(timezone.utc) - datetime.fromisoformat(activated_at)
            if age.total_seconds() < 86400:  # 24h
                _cache = {"tier": data.get("tier", "pro"), "valid": True, "key": data["key"]}
                return _cache
        except Exception:
            pass

    # Network re-validation
    try:
        payload = json.dumps({
            "license_key": data["key"],
            "instance_id": data.get("instance_id", ""),
        }).encode()
        req = urllib.request.Request(
            LEMON_API_URL,
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            result = json.loads(resp.read())

        if result.get("valid"):
            data["valid"] = True
            data["activated_at"] = datetime.now(timezone.utc).isoformat()
            _save_license_file(data)
            _cache = {"tier": "pro", "valid": True, "key": data["key"]}
        else:
            _cache = {"tier": "free", "valid": False, "key": data["key"]}
    except Exception:
        # Network error — trust local cache
        _cache = {"tier": data.get("tier", "pro"), "valid": data.get("valid", True), "key": data["key"]}

    return _cache


def is_pro() -> bool:
    """Returns True if a valid Pro license is active."""
    return validate()["tier"] == "pro" and validate()["valid"]


def check_memory_limit(current_count: int) -> None:
    """
    Raise MemoryLimitError if free tier and at/above limit.
    Call before every add operation.
    """
    if not is_pro() and current_count >= FREE_MEMORY_LIMIT:
        raise MemoryLimitError(
            f"🔒 Free tier limit reached ({FREE_MEMORY_LIMIT} memories).\n"
            f"   Upgrade to IronMemory Pro for unlimited storage:\n"
            f"   ironmemory license activate <your-key>\n"
            f"   Get your key at: https://ironmemory.dev/pro"
        )


def require_pro(feature: str) -> None:
    """Raise ProRequiredError if not on Pro tier."""
    if not is_pro():
        raise ProRequiredError(
            f"🔒 '{feature}' requires IronMemory Pro.\n"
            f"   ironmemory license activate <your-key>\n"
            f"   Get your key at: https://ironmemory.dev/pro"
        )


class MemoryLimitError(Exception):
    pass


class ProRequiredError(Exception):
    pass
