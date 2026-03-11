"""
IronMemory config — portable paths, Gemini API key loading.
All data stored in ~/.ironmemory/ — completely independent of any AI agent.
"""
import os
import re
from pathlib import Path

# ─── Portable storage directory ──────────────────────────────────────────────
IRONMEMORY_DIR = Path.home() / ".ironmemory"
STORAGE        = IRONMEMORY_DIR / "storage"
DATA_DIR       = IRONMEMORY_DIR / "data"
CONFIG_FILE    = IRONMEMORY_DIR / "config.json"
LICENSE_FILE   = IRONMEMORY_DIR / ".license"
ENV_FILE       = IRONMEMORY_DIR / ".env"
CONTEXT_FILE   = IRONMEMORY_DIR / "context.md"   # optional user context for classifier

# ─── Internal model config — fixed, don't change ─────────────────────────────
LLM_MODEL   = "gemini-2.5-flash"
EMBED_MODEL = "models/gemini-embedding-001"
EMBED_DIM   = 3072

# ─── ChromaDB paths ──────────────────────────────────────────────────────────
CHROMA_PATH = str(STORAGE / "chromadb")


def ensure_dirs():
    """Create all required directories if they don't exist."""
    for d in [IRONMEMORY_DIR, STORAGE, DATA_DIR,
              STORAGE / "chromadb", STORAGE / "vault", STORAGE / "lightrag"]:
        d.mkdir(parents=True, exist_ok=True)


def get_api_key() -> str:
    """
    Read GEMINI_API_KEY from multiple sources, in priority order:
      1. GEMINI_API_KEY env var
      2. ~/.ironmemory/.env  (GEMINI_API_KEY=AIza...)
    """
    # 1. Environment variable
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key

    # 2. ~/.ironmemory/.env file
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            if k.strip() == "GEMINI_API_KEY":
                val = v.strip().strip('"').strip("'")
                if val and val.startswith("AIza"):
                    return val

    return ""


def get_user_context() -> str:
    """
    Load optional user context from ~/.ironmemory/context.md.
    This is appended to the classifier's system prompt for personalization.
    """
    if CONTEXT_FILE.exists():
        try:
            return CONTEXT_FILE.read_text(encoding="utf-8").strip()
        except Exception:
            pass
    return ""
