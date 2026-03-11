#!/usr/bin/env python3
"""
IronMemory MCP Server — exposes IronMemory as a native tool in Claude/GPT.

Tools:
  - ironmemory_search: semantic search across all memories
  - ironmemory_add: save a fact/contact/task/etc to memory
  - ironmemory_status: system status

Claude Desktop config (~/.claude/mcp.json):
{
  "mcpServers": {
    "ironmemory": {
      "command": "ironmemory",
      "args": ["mcp"]
    }
  }
}

Or if installed in a venv:
{
  "mcpServers": {
    "ironmemory": {
      "command": "/path/to/venv/bin/ironmemory",
      "args": ["mcp"]
    }
  }
}
"""
import sys
import os
from pathlib import Path

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types

app = Server("ironmemory")


@app.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="ironmemory_search",
            description=(
                "Search the persistent memory system: facts, contacts, tasks, research, "
                "documents, API keys, and all stored information. "
                "ALWAYS call this before saying 'I don't know' or before doing a web search. "
                "Use it to find: saved contacts, addresses, API keys, preferences, "
                "tasks, research data, and any previously stored information."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to search for (e.g. 'phone number John', 'API key', 'my address')"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max results to return (default: 5)",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        ),
        types.Tool(
            name="ironmemory_add",
            description=(
                "Save any important information to persistent memory. "
                "Use this when the user gives you information they want remembered: "
                "contacts, facts, preferences, API keys, tasks, research, documents."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The information to save"
                    },
                    "category": {
                        "type": "string",
                        "description": "Optional category override",
                        "enum": ["fact", "contact", "task", "research", "document", "note", "api_key", "sensitive", "media"]
                    }
                },
                "required": ["text"]
            }
        ),
        types.Tool(
            name="ironmemory_status",
            description="Get IronMemory system status: memory count, license tier, storage info.",
            inputSchema={
                "type": "object",
                "properties": {}
            }
        )
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    if name == "ironmemory_search":
        query = arguments.get("query", "")
        limit = int(arguments.get("limit", 5))

        try:
            from .core.facts import search_facts, search_raw
            from ._config import get_api_key

            if not get_api_key():
                return [types.TextContent(type="text", text="[IronMemory] No API key. Run: ironmemory setup")]

            lines = []

            try:
                facts = search_facts(query, limit=limit)
                if facts:
                    lines.append("📚 Facts:")
                    for r in facts:
                        mem   = r.get("memory", r) if isinstance(r, dict) else r
                        score = r.get("score", "")
                        score_str = f" [{score:.2f}]" if score else ""
                        lines.append(f"  • {mem}{score_str}")
            except Exception as e:
                lines.append(f"  (facts search unavailable: {e})")

            try:
                raw = search_raw(query, limit=limit)
                if raw:
                    lines.append("\n🗄️ Raw:")
                    for r in raw:
                        lines.append(f"  • [{r.get('score',0):.2f}] {r.get('memory','')[:200]}")
            except Exception:
                pass

            if not lines:
                return [types.TextContent(type="text", text=f"No results found for: {query}")]

            return [types.TextContent(type="text", text="\n".join(lines))]

        except Exception as e:
            return [types.TextContent(type="text", text=f"[IronMemory] Search error: {e}")]

    elif name == "ironmemory_add":
        text     = arguments.get("text", "")
        category = arguments.get("category", "")

        if not text:
            return [types.TextContent(type="text", text="[IronMemory] Empty text — nothing to save.")]

        try:
            from .core.organizer import classify, _FORCED_STORE, _DEFAULT_STORE
            from .core.facts import count_facts
            from ._license import check_memory_limit, MemoryLimitError, is_pro

            try:
                check_memory_limit(count_facts())
            except MemoryLimitError as e:
                return [types.TextContent(type="text", text=str(e))]

            cls       = classify(text)
            cat       = category if category else cls["category"]
            store_as  = _FORCED_STORE.get(cat, _DEFAULT_STORE.get(cat, cls["store_as"]))

            if store_as == "vault":
                from .core.vault import vault_add
                entry_id = vault_add(cls["label"], text, category=cat)
                return [types.TextContent(type="text", text=f"✅ Saved to encrypted vault. ID: {entry_id}")]

            elif store_as == "kg" and is_pro():
                from .core.facts import store_raw
                from .core.knowledge import ingest_text
                store_raw(cls["summary"], tags=cls["tags"] + ["kg"])
                ingest_text(text)
                return [types.TextContent(type="text", text=f"✅ Saved to Knowledge Graph.")]

            elif store_as == "mem0":
                from .core.facts import add_fact, store_raw
                result = add_fact(text)
                ids = []
                if isinstance(result, dict):
                    for item in result.get("results", []):
                        if isinstance(item, dict) and "id" in item:
                            ids.append(item["id"][:8])
                if ids:
                    return [types.TextContent(type="text", text=f"✅ Saved to mem0. ID(s): {', '.join(ids)}")]
                else:
                    from .core.facts import store_raw
                    doc_id = store_raw(text, tags=cls["tags"])
                    return [types.TextContent(type="text", text=f"✅ Saved to ChromaDB. ID: {doc_id}")]
            else:
                from .core.facts import store_raw
                doc_id = store_raw(text, tags=cls["tags"])
                return [types.TextContent(type="text", text=f"✅ Saved to ChromaDB ({cat}). ID: {doc_id}")]

        except Exception as e:
            return [types.TextContent(type="text", text=f"[IronMemory] Error saving: {e}")]

    elif name == "ironmemory_status":
        try:
            from ._config import get_api_key, IRONMEMORY_DIR
            from ._license import validate, FREE_MEMORY_LIMIT, is_pro

            lic  = validate()
            tier = lic["tier"].upper()
            lines = [
                f"🧠 IronMemory Status",
                f"📋 License: {tier}",
                f"💾 Storage: {IRONMEMORY_DIR}",
            ]

            if not get_api_key():
                lines.append("🔑 Gemini API: ❌ Missing (run: ironmemory setup)")
            else:
                try:
                    from .core.facts import count_facts
                    n = count_facts()
                    if is_pro():
                        lines.append(f"🧮 Memories: {n} (unlimited — Pro)")
                    else:
                        lines.append(f"🧮 Memories: {n} / {FREE_MEMORY_LIMIT} (Free tier)")
                except Exception:
                    lines.append("🧮 Memories: (unavailable)")

            return [types.TextContent(type="text", text="\n".join(lines))]
        except Exception as e:
            return [types.TextContent(type="text", text=f"[IronMemory] Status error: {e}")]

    return [types.TextContent(type="text", text=f"Unknown tool: {name}")]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
