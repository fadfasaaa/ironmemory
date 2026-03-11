# 🧠 IronMemory

**Agent-agnostic persistent AI memory system.**  
Works with Claude, GPT, Gemini, and any MCP-compatible AI client.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://python.org)

---

## What is IronMemory?

IronMemory gives your AI assistant a **persistent memory that survives across sessions**.  
Switch between Claude, GPT, Gemini — your memories follow you everywhere.

- **9-category auto-classification** (facts, contacts, tasks, research, documents, API keys, sensitive data, media, notes)
- **Semantic search** with Gemini 3072-dim embeddings
- **Local-first** — all data stored on your machine in `~/.ironmemory/`
- **MCP server** — plug into Claude Desktop, Cursor, or any MCP client
- **Encrypted vault** for sensitive data (Fernet AES-128)
- **Knowledge graph** for documents and long-form content (Pro)

---

## Install

```bash
curl -sSL https://raw.githubusercontent.com/fadfasaaa/ironmemory/main/install.sh | bash
```

Or with pip:

```bash
pip install git+https://github.com/fadfasaaa/ironmemory.git
```

---

## Quick Start

```bash
# 1. Setup (set your Gemini API key)
ironmemory setup

# 2. Save memories
ironmemory add "John Smith — phone: +1 555-0123, email: john@example.com"
ironmemory add "API key: sk-abc123..." --cat api_key
ironmemory add "TODO: Deploy to production on Friday"

# 3. Search
ironmemory search "John phone number"
ironmemory search "deployment task"

# 4. Check status
ironmemory status
```

---

## Connect to Claude Desktop

Add to `~/.claude/mcp.json`:

```json
{
  "mcpServers": {
    "ironmemory": {
      "command": "ironmemory",
      "args": ["mcp"]
    }
  }
}
```

Then restart Claude Desktop. Claude will now automatically use IronMemory to remember things across sessions.

---

## Commands

| Command | Description |
|---------|-------------|
| `ironmemory setup` | First-time setup (API key, directories) |
| `ironmemory add "text"` | Save with auto-classification |
| `ironmemory add --cat fact "text"` | Save with category override |
| `ironmemory search "query"` | Semantic search |
| `ironmemory recall` | Recall all memories |
| `ironmemory recall "topic"` | Recall by topic |
| `ironmemory doc /path/file` | Memorize a document (PDF/MD/TXT/DOCX) |
| `ironmemory status` | System status |
| `ironmemory export` | Export to JSON backup |
| `ironmemory import backup.json` | Import from backup |
| `ironmemory mcp` | Start MCP server |

### Pro Commands

| Command | Description |
|---------|-------------|
| `ironmemory vault add --name "VISA" "4532..."` | Store encrypted sensitive data |
| `ironmemory vault search "visa"` | Search vault (decrypted) |
| `ironmemory vault list` | List vault entries |
| `ironmemory kg "query"` | Deep knowledge graph query |
| `ironmemory license activate KEY` | Activate Pro license |

---

## Free vs Pro

| Feature | Free | Pro |
|---------|------|-----|
| Memories | 100 max | Unlimited |
| Auto-classification | ✅ Heuristic | ✅ Heuristic + AI (qwen2.5:7b) |
| Semantic search | ✅ | ✅ |
| Encrypted vault | ❌ | ✅ |
| Knowledge graph (LightRAG) | ❌ | ✅ |
| Document ingestion | Basic | Full KG |
| MCP server | ✅ | ✅ |
| Export / Import | ✅ | ✅ |

**Get Pro:** [ironmemory.dev/pro](https://ironmemory.dev/pro)

---

## Requirements

- Python 3.10+
- Gemini API key (free at [aistudio.google.com](https://aistudio.google.com/app/apikey))
- Ollama + qwen2.5:7b (optional, for AI classification — heuristic fallback always works)

---

## Architecture

```
~/.ironmemory/
├── storage/
│   ├── chromadb/          # Vector database (semantic search)
│   ├── vault/             # Encrypted sensitive data
│   └── lightrag/          # Knowledge graph (Pro)
├── .env                   # GEMINI_API_KEY
├── .license               # Pro license key
└── context.md             # Optional: your personal context for classifier
```

**Storage layers:**
- `mem0` — narrative facts and contacts (LLM extraction)
- `ChromaDB raw` — direct vector storage (API keys, tasks, research)
- `Vault` — Fernet AES-128 encrypted (sensitive data)
- `LightRAG` — knowledge graph for long documents (Pro)

---

## License

MIT — see [LICENSE](LICENSE)

---

*IronMemory — your memories, your machine, any AI.*
