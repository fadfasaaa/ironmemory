"""
Organizer — AI classifier using qwen2.5:7b via Ollama (local, private).
Fallback: heuristic pattern matching (works offline, no Ollama needed).

classify(text) → {"category", "label", "tags", "store_as", "summary", "confidence"}

9 categories:
  api_key   → store_as: raw   (API keys, tokens)
  sensitive → store_as: vault (encrypted Fernet AES-128)
  fact      → store_as: mem0  (facts, preferences, settings)
  contact   → store_as: mem0  (people, phones, addresses, emails)
  media     → store_as: raw   (media files, links)
  task      → store_as: raw   (workflows, commands, reminders)
  research  → store_as: raw   (analysis, statistics, search results)
  document  → store_as: kg    (long text >200 words, books, PDFs, docs)
  note      → store_as: raw   (everything else)
"""
import json
import re
import urllib.request
import urllib.error
from typing import TypedDict

from .._config import get_user_context

OLLAMA_URL   = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:7b"
TIMEOUT_SEC  = 30

SYSTEM_PROMPT_BASE = """\
You are a classification system for a personal knowledge base.
Receive text and return ONLY a valid JSON object (no extra text, no markdown).

Fields required in JSON:
- category: one of [api_key, sensitive, fact, contact, media, task, research, document, note]
- label: short descriptive string (max 60 chars)
- tags: array of max 5 short relevant strings
- store_as: one of [raw, mem0, vault, kg]
- summary: short string describing the content (max 120 chars)
- confidence: float 0.0-1.0 (how certain you are about the classification)

Strict classification rules:
- api_key    → API keys/tokens (AIza..., Bearer ..., access_token, secret_key) → store_as: raw
- sensitive  → personal banking/identity: card number, PIN, CVV, IBAN, SSN, password → store_as: vault
- fact       → short preference, system rule, personal setting → store_as: mem0
- contact    → 1 person (name + phone/address/email) → store_as: mem0
              → list of contacts / multiple people / multiple addresses → store_as: raw
- media      → torrent link/magnet, media filename, stream link, yt-dlp URL → store_as: raw
- task       → workflow, command, reminder with concrete action, step-by-step → store_as: raw
- research   → analysis, statistics, search results, market data → store_as: raw
- document   → long text >200 words: book, article, PDF, API docs, tutorial → store_as: kg
- note       → free notes, ideas, anything else → store_as: raw
"""

_FORCED_STORE = {
    "api_key":   "raw",
    "sensitive": "vault",
}

_DEFAULT_STORE = {
    "api_key":   "raw",
    "sensitive": "vault",
    "fact":      "mem0",
    "contact":   "mem0",
    "media":     "raw",
    "task":      "raw",
    "research":  "raw",
    "document":  "kg",
    "note":      "raw",
}

VALID_CATEGORIES = set(_DEFAULT_STORE.keys())
CONFIDENCE_WARN_THRESHOLD = 0.6


class Classification(TypedDict):
    category: str
    label: str
    tags: list
    store_as: str
    summary: str
    confidence: float


def classify(text: str) -> Classification:
    """
    Classify text using qwen2.5:7b local. Heuristic fallback if Ollama unavailable.
    """
    try:
        return _classify_ollama(text)
    except Exception:
        return _classify_heuristic(text)


def confidence_warning(cls: Classification):
    if cls["confidence"] < CONFIDENCE_WARN_THRESHOLD:
        return (
            f"⚠️  Low confidence ({cls['confidence']:.0%}) for category '{cls['category']}'. "
            f"Use --cat to override manually."
        )
    return None


def _classify_ollama(text: str) -> Classification:
    dynamic_blocks = ""

    # Add user context if available
    user_ctx = get_user_context()
    if user_ctx:
        dynamic_blocks += f"\nUser context (personalization):\n{user_ctx}\n"

    try:
        from .workflow_detector import build_dynamic_prompt
        dyn = build_dynamic_prompt()
        if dyn:
            dynamic_blocks += dyn
    except Exception:
        pass

    try:
        from .memory_log import get_similar_past
        past = get_similar_past(text, limit=2)
        if past:
            lines = ["\nConfirmed examples from your history (few-shot real):"]
            for p in past:
                lines.append(
                    f'- "{p["snippet"][:80]}" → {p["category_final"]} / {p["store_as"]}'
                )
            dynamic_blocks += "\n".join(lines)
    except Exception:
        pass

    snippet = text[:1500].replace('"', '\\"').replace('\n', ' ')
    full_prompt = SYSTEM_PROMPT_BASE + dynamic_blocks + f'\n\nText to classify:\n"{snippet}"'

    payload = json.dumps({
        "model": OLLAMA_MODEL,
        "format": "json",
        "stream": False,
        "prompt": full_prompt,
        "options": {"temperature": 0.1, "num_predict": 250},
    }).encode()

    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as resp:
        result = json.loads(resp.read())

    raw_json = result.get("response", "{}")
    parsed = json.loads(raw_json)
    return _normalize(parsed, text)


def _normalize(parsed: dict, text: str) -> Classification:
    category = parsed.get("category", "note").lower().strip()
    store_as  = parsed.get("store_as", "raw").lower().strip()

    if category not in VALID_CATEGORIES:
        category = "note"
    if store_as not in {"raw", "mem0", "vault", "kg"}:
        store_as = "raw"

    if category in _FORCED_STORE:
        store_as = _FORCED_STORE[category]
    elif store_as not in {"raw", "mem0", "vault", "kg"}:
        store_as = _DEFAULT_STORE.get(category, "raw")

    tags = parsed.get("tags", [])
    if not isinstance(tags, list):
        tags = [str(tags)]
    tags = [str(t).lower()[:30] for t in tags[:5]]

    try:
        confidence = float(parsed.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = max(0.0, min(1.0, confidence))

    return Classification(
        category=category,
        label=str(parsed.get("label", text[:60])),
        tags=tags,
        store_as=store_as,
        summary=str(parsed.get("summary", text[:120])),
        confidence=confidence,
    )


def _classify_heuristic(text: str) -> Classification:
    """Fast fallback without LLM — pattern matching on text."""
    t  = text.lower()
    wc = len(text.split())

    # SENSITIVE: banking/identity data
    sensitive_patterns = [
        r'\b\d{4}[\s\-]\d{4}[\s\-]\d{4}[\s\-]\d{4}\b',
        r'\bpin\b.{0,40}\d{4,6}',
        r'\bcvv\b.{0,10}\d{3,4}',
        r'\biban\b',
        r'\bssn\b',
        r'\bpassword\b', r'\bparola\b',
        r'bank\s+account',
    ]
    for pat in sensitive_patterns:
        if re.search(pat, t):
            return Classification(category="sensitive", label=text[:60],
                                  tags=["sensitive", "personal"], store_as="vault",
                                  summary=text[:120], confidence=0.92)

    # API KEY
    api_patterns = [
        r'AIza[A-Za-z0-9_\-]{30,}',
        r'pplx-[a-zA-Z0-9]+',
        r'sk-[a-zA-Z0-9]{32,}',
        r'bearer\s+\S{10,}',
        r'api[_\s]key\s*[=:]\s*\S+',
        r'secret[_\s]key\s*[=:]\s*\S+',
        r'access[_\s]token\s*[=:]\s*\S+',
    ]
    for pat in api_patterns:
        if re.search(pat, text):
            return Classification(category="api_key", label=text[:60],
                                  tags=["api", "credential"], store_as="raw",
                                  summary=text[:120], confidence=0.85)

    # CONTACT
    contact_patterns = [
        r'\b\+?1?\s*\(?\d{3}\)?[\s\-]\d{3}[\s\-]\d{4}\b',  # US phone
        r'\b07\d{8}\b',           # RO phone
        r'\b@[a-z0-9_.]+\.[a-z]{2,}',
        r'phone\s*[=:]\s*\S+',
        r'address\s*[=:]\s*\S+',
        r'email\s*[=:]\s*\S+',
    ]
    for pat in contact_patterns:
        if re.search(pat, t):
            return Classification(category="contact", label=text[:60],
                                  tags=["contact", "person"], store_as="mem0",
                                  summary=text[:120], confidence=0.80)

    # MEDIA
    media_keywords = [
        'magnet:?xt=', 'torrent', '.mkv', '.mp4', '.mp3', '.m4b',
        'audiobook', 'yt-dlp', 'youtube.com', 'youtu.be', 'subtitl',
    ]
    if any(kw in t for kw in media_keywords):
        return Classification(category="media", label=text[:60],
                              tags=["media"], store_as="raw",
                              summary=text[:120], confidence=0.88)

    # TASK
    task_patterns = [
        r'\bworkflow\b', r'\breminder\b', r'\bstep\s+\d', r'\btodo\b',
        r'\bcommand\b', r'\brun\b.{0,20}\bscript\b',
    ]
    for pat in task_patterns:
        if re.search(pat, t):
            return Classification(category="task", label=text[:60],
                                  tags=["task", "workflow"], store_as="raw",
                                  summary=text[:120], confidence=0.82)

    # FACT
    fact_keywords = ['prefer', 'setting', 'config', 'always', 'default', 'rule', 'prefer']
    if any(kw in t for kw in fact_keywords):
        return Classification(category="fact", label=text[:60],
                              tags=["fact"], store_as="mem0",
                              summary=text[:120], confidence=0.78)

    # RESEARCH
    research_keywords = [
        'statistics', 'analysis', 'data', 'results', 'probability',
        'comparison', 'benchmark', 'report', 'market',
    ]
    if any(kw in t for kw in research_keywords):
        return Classification(category="research", label=text[:60],
                              tags=["research"], store_as="raw",
                              summary=text[:120], confidence=0.80)

    # DOCUMENT: long text
    if wc > 200:
        return Classification(category="document", label=text[:60],
                              tags=["document"], store_as="kg",
                              summary=text[:120], confidence=0.85)

    # NOTE: fallback
    return Classification(category="note", label=text[:60],
                          tags=["note"], store_as="raw",
                          summary=text[:120], confidence=0.60)


def is_ollama_running() -> bool:
    try:
        urllib.request.urlopen("http://localhost:11434/", timeout=2)
        return True
    except Exception:
        return False
