#!/usr/bin/env python3
"""
IronMemory CLI — Agent-agnostic persistent memory system.

Usage:
  ironmemory setup                         # First-time setup (API key, dirs)
  ironmemory add "text"                    # Save with auto-classification
  ironmemory add --cat fact "text"         # Override category
  ironmemory search "query"               # Semantic search
  ironmemory recall [topic]               # Recall all or by topic
  ironmemory status                        # System status
  ironmemory doc /path/to/file            # Memorize document (PDF/MD/TXT/DOCX)
  ironmemory kg "query"                   # Deep knowledge graph query (Pro)
  ironmemory vault add --name "X" "data"  # Store encrypted sensitive data (Pro)
  ironmemory vault search "query"         # Search vault (Pro)
  ironmemory vault list                   # List vault entries (Pro)
  ironmemory vault get ID                 # Get vault entry (Pro)
  ironmemory vault del ID                 # Delete vault entry (Pro)
  ironmemory feedback                     # Show recent classifications
  ironmemory feedback --cat note          # Correct last classification
  ironmemory patterns                     # Show auto-detected patterns
  ironmemory patterns --stats             # Accuracy stats per category
  ironmemory export                       # Export all memories to JSON
  ironmemory import backup.json           # Import from backup
  ironmemory license activate KEY         # Activate Pro license
  ironmemory license status               # Show license status
  ironmemory mcp                          # Start MCP server (for Claude/GPT integration)
"""
import sys
import json
import argparse
from pathlib import Path


def cmd_setup(args):
    """First-time setup: create dirs, set API key."""
    from ._config import ensure_dirs, ENV_FILE, IRONMEMORY_DIR, CONTEXT_FILE

    ensure_dirs()
    print(f"✅ IronMemory directory: {IRONMEMORY_DIR}")

    api_key = ""
    if args.api_key:
        api_key = args.api_key.strip()
    else:
        from ._config import get_api_key
        existing = get_api_key()
        if existing:
            print(f"✅ Gemini API key already configured: {existing[:12]}...")
            api_key = existing
        else:
            print("\nTo use IronMemory, you need a Gemini API key.")
            print("Get one free at: https://aistudio.google.com/app/apikey")
            api_key = input("Enter your GEMINI_API_KEY: ").strip()

    if api_key:
        # Write to ~/.ironmemory/.env
        env_lines = []
        if ENV_FILE.exists():
            for line in ENV_FILE.read_text().splitlines():
                if not line.startswith("GEMINI_API_KEY"):
                    env_lines.append(line)
        env_lines.append(f"GEMINI_API_KEY={api_key}")
        ENV_FILE.write_text("\n".join(env_lines) + "\n")
        import os, stat
        os.chmod(ENV_FILE, stat.S_IRUSR | stat.S_IWUSR)
        print(f"✅ API key saved to {ENV_FILE}")

    if not CONTEXT_FILE.exists():
        CONTEXT_FILE.write_text(
            "# Your personal context (optional)\n"
            "# Add details about yourself to improve classification accuracy.\n"
            "# Example:\n"
            "# - Name: John Doe\n"
            "# - Location: New York, USA\n"
            "# - Projects: My project names\n"
        )
        print(f"✅ Context file created: {CONTEXT_FILE} (edit to personalize)")

    print("\n🧠 IronMemory is ready!")
    print("   ironmemory add 'Your first memory'")
    print("   ironmemory mcp  # Start MCP server for Claude/GPT integration")


def cmd_add(args):
    """Save a memory with auto-classification."""
    if not args.text or args.text == ["-"]:
        text = sys.stdin.read().strip()
    else:
        text = " ".join(args.text)
    if not text:
        print("[IronMemory] ❌ Empty text — nothing to save.")
        return

    from ._config import get_api_key
    if not get_api_key():
        print("[IronMemory] ❌ No API key. Run: ironmemory setup")
        sys.exit(1)

    from ._license import check_memory_limit, MemoryLimitError
    from .core.facts import count_facts
    try:
        check_memory_limit(count_facts())
    except MemoryLimitError as e:
        print(f"[IronMemory] {e}")
        sys.exit(1)

    from .core.organizer import classify, is_ollama_running, confidence_warning
    from .core.organizer import _FORCED_STORE, _DEFAULT_STORE

    force_cat = getattr(args, "cat", None)
    ollama_ok = is_ollama_running()
    if not ollama_ok:
        print("[IronMemory] ⚠️  Ollama offline — heuristic classification active.")

    cls      = classify(text)
    category = force_cat if force_cat else cls["category"]
    store_as = cls["store_as"]
    label    = cls["label"]

    if force_cat:
        store_as = _FORCED_STORE.get(force_cat, _DEFAULT_STORE.get(force_cat, cls["store_as"]))

    source   = "qwen2.5:7b" if ollama_ok else "heuristic"
    conf_str = f" [{cls['confidence']:.0%}]" if not force_cat else ""
    print(f"[IronMemory] 🧠 [{source}]{conf_str} → {category.upper()} | {label[:60]}")

    if not force_cat:
        warn = confidence_warning(cls)
        if warn:
            print(f"[IronMemory] {warn}")

    print(f"[IronMemory] Saving to {store_as.upper()}...")

    try:
        if store_as == "vault":
            from .core.vault import vault_add
            entry_id = vault_add(label, text, category=force_cat or category)
            print(f"[IronMemory] ✅ Saved to encrypted VAULT. ID: {entry_id}")

        elif store_as == "raw":
            from .core.facts import store_raw
            doc_id = store_raw(text, tags=cls["tags"])
            print(f"[IronMemory] ✅ Saved to ChromaDB raw. ID: {doc_id}")

        elif store_as == "kg":
            from .core.facts import store_raw
            from .core.knowledge import ingest_text
            from ._license import is_pro
            store_raw(cls["summary"], tags=cls["tags"] + ["kg"])
            if is_pro():
                ok = ingest_text(text)
                if ok:
                    print(f"[IronMemory] ✅ Saved to Knowledge Graph (LightRAG).")
                else:
                    print(f"[IronMemory] ⚠️  KG unavailable — saved to ChromaDB raw.")
            else:
                print(f"[IronMemory] ✅ Saved to ChromaDB raw (KG requires Pro).")

        else:  # mem0
            from .core.facts import add_fact, store_raw
            result = add_fact(text)
            ids = []
            if isinstance(result, dict):
                for item in result.get("results", []):
                    if isinstance(item, dict) and "id" in item:
                        ids.append(item["id"][:8])
            if ids:
                print(f"[IronMemory] ✅ Saved to mem0. ID(s): {', '.join(ids)}")
            else:
                doc_id = store_raw(text, tags=cls["tags"])
                print(f"[IronMemory] ✅ Saved to ChromaDB raw (mem0→raw fallback). ID: {doc_id}")

    except Exception as e:
        print(f"[IronMemory] ❌ Error: {e}")
        sys.exit(1)

    try:
        from .core.memory_log import log_classification
        log_classification(
            snippet=text[:300],
            category_ai=cls["category"],
            category_final=category,
            store_as=store_as,
            confirmed=(category == cls["category"]),
        )
    except Exception:
        pass


def cmd_search(args):
    """Semantic search across all memories."""
    query = " ".join(args.query)
    print(f"[IronMemory] Searching: {query}\n")

    from .core.facts import search_facts, search_raw
    try:
        results = search_facts(query, limit=args.limit)
    except Exception as e:
        print(f"[IronMemory] ❌ Search error: {e}")
        sys.exit(1)

    found = False
    if results:
        found = True
        print("📚 Facts (mem0):")
        for r in results:
            mem = r.get("memory", r) if isinstance(r, dict) else r
            score = r.get("score", "") if isinstance(r, dict) else ""
            score_str = f"  [{score:.2f}]" if score else ""
            print(f"  • {mem}{score_str}")

    try:
        raw_results = search_raw(query, limit=args.limit)
        if raw_results:
            found = True
            print("\n🗄️  Raw storage (ChromaDB):")
            for r in raw_results:
                mem   = r.get("memory", "")
                score = r.get("score", 0)
                print(f"  • [{score:.2f}] {mem[:200]}")
    except Exception:
        pass

    if not found:
        print("[IronMemory] No results found.")


def cmd_recall(args):
    """Recall all or by topic."""
    topic = " ".join(args.topic) if args.topic else None
    if topic:
        cmd_search(argparse.Namespace(query=[topic], limit=10))
        return

    from .core.facts import get_all_facts
    try:
        facts = get_all_facts()
    except Exception as e:
        print(f"[IronMemory] ❌ Error: {e}")
        sys.exit(1)

    if not facts:
        print("[IronMemory] No memories found.")
        return

    print(f"📚 All memories ({len(facts)} total):\n")
    for f in facts:
        mem = f.get("memory", f) if isinstance(f, dict) else f
        print(f"  • {mem}")


def cmd_doc(args):
    """Memorize a document (PDF, MD, TXT, DOCX, HTML, JSON)."""
    from .core.extractor import extract_text
    from ._config import get_api_key

    if not get_api_key():
        print("[IronMemory] ❌ No API key. Run: ironmemory setup")
        sys.exit(1)

    path = args.path
    try:
        text, meta = extract_text(path)
    except Exception as e:
        print(f"[IronMemory] ❌ Cannot read file: {e}")
        sys.exit(1)

    print(f"[IronMemory] 📄 Loaded: {meta['filename']} ({meta['words']} words, {meta['size_kb']} KB)")

    from ._license import is_pro
    from .core.facts import store_raw

    if meta["words"] > 200 and is_pro():
        from .core.knowledge import ingest_text
        store_raw(text[:500], tags=["document", meta["type"]])
        ok = ingest_text(text)
        if ok:
            print(f"[IronMemory] ✅ Ingested into Knowledge Graph.")
        else:
            print(f"[IronMemory] ⚠️  KG unavailable — stored in ChromaDB.")
    else:
        doc_id = store_raw(text[:2000], tags=["document", meta["type"]])
        print(f"[IronMemory] ✅ Stored in ChromaDB. ID: {doc_id}")
        if meta["words"] > 200 and not is_pro():
            print(f"[IronMemory] 💡 Full KG ingestion requires Pro. ironmemory.dev/pro")


def cmd_kg(args):
    """Deep knowledge graph query (Pro)."""
    query = " ".join(args.query)
    from .core.knowledge import query_kg
    result = query_kg(query, mode=args.mode)
    print(result)


def cmd_vault(args):
    """Vault management commands."""
    if args.vault_cmd == "add":
        from .core.vault import vault_add
        name     = args.name or args.data[:40]
        category = args.cat or "general"
        entry_id = vault_add(name, args.data, category=category)
        print(f"[IronMemory] ✅ Vault entry saved. ID: {entry_id}")

    elif args.vault_cmd == "search":
        from .core.vault import vault_search
        results = vault_search(" ".join(args.query))
        if not results:
            print("[IronMemory] No vault entries found.")
            return
        for r in results:
            print(f"[{r['entry_id']}] {r['name']} ({r['category']}) → {r['data']}")

    elif args.vault_cmd == "list":
        from .core.vault import vault_list
        entries = vault_list()
        if not entries:
            print("[IronMemory] Vault is empty.")
            return
        for e in entries:
            print(f"[{e['entry_id']}] {e['name']} ({e['category']}) — {e['created']}")

    elif args.vault_cmd == "get":
        from .core.vault import vault_get
        entry = vault_get(args.entry_id)
        if not entry:
            print(f"[IronMemory] Entry not found: {args.entry_id}")
            return
        print(f"Name:     {entry['name']}")
        print(f"Category: {entry['category']}")
        print(f"Created:  {entry['created']}")
        print(f"Data:     {entry['data']}")

    elif args.vault_cmd == "del":
        from .core.vault import vault_delete
        ok = vault_delete(args.entry_id)
        if ok:
            print(f"[IronMemory] ✅ Vault entry deleted: {args.entry_id}")
        else:
            print(f"[IronMemory] ❌ Failed to delete: {args.entry_id}")


def cmd_feedback(args):
    """Show recent classifications or correct the last one."""
    if args.cat:
        from .core.memory_log import correct_last
        ok = correct_last(args.cat)
        if ok:
            print(f"[IronMemory] ✅ Last classification corrected to: {args.cat}")
        else:
            print("[IronMemory] No entries to correct.")
        return

    from .core.memory_log import get_recent
    entries = get_recent(limit=10)
    if not entries:
        print("[IronMemory] No classification history.")
        return

    print("📋 Recent classifications:\n")
    for e in entries:
        confirmed = "✅" if e["confirmed"] else "✏️  corrected"
        ai_cat    = e["category_ai"]
        final_cat = e["category_final"]
        cat_str   = f"{ai_cat}" if ai_cat == final_cat else f"{ai_cat} → {final_cat}"
        ts        = e["timestamp"][:16].replace("T", " ")
        print(f"  {confirmed} [{ts}] {cat_str} / {e['store_as']}")
        print(f"     \"{e['snippet'][:80]}...\"")


def cmd_patterns(args):
    """Show auto-detected patterns or accuracy stats."""
    if args.stats:
        from .core.workflow_detector import get_accuracy_stats
        stats = get_accuracy_stats()
        print(f"📊 Classifier accuracy stats (total: {stats['total']} entries):")
        print(f"   Overall confirmed rate: {stats['confirmed_rate']:.0%}\n")
        for cat, data in sorted(stats["by_category"].items()):
            corr = f" → most often corrected to: {data['most_corrected_to']}" if data["most_corrected_to"] else ""
            print(f"  {cat:12s}: {data['accuracy']:.0%} accuracy ({data['total']} entries){corr}")
        return

    from .core.workflow_detector import detect_patterns
    rules = detect_patterns(min_count=2)
    if not rules:
        print("[IronMemory] Not enough data yet for pattern detection.")
        return

    print("🔍 Auto-detected patterns:\n")
    for r in rules:
        rate_str = f"  ⚠️  AI error rate: {r['correction_rate']:.0%}" if r["correction_rate"] > 0.2 else ""
        print(f"  \"{r['pattern']}\" → {r['category']} / {r['store_as']}  ({r['count']} times){rate_str}")


def cmd_status(args):
    """Display system status."""
    from ._config import IRONMEMORY_DIR, STORAGE, CHROMA_PATH
    from ._license import validate

    print("🧠 IronMemory Status")
    print("=" * 40)

    # License
    lic = validate()
    tier    = lic["tier"].upper()
    key_str = f"  Key: {lic['key'][:16]}..." if lic.get("key") else ""
    print(f"📋 License:  {tier}{key_str}")

    # API Key
    from ._config import get_api_key
    api_key = get_api_key()
    if api_key:
        print(f"🔑 Gemini:   ✅ {api_key[:12]}...")
    else:
        print("🔑 Gemini:   ❌ Missing (run: ironmemory setup)")

    # Storage
    chroma_size = sum(
        f.stat().st_size for f in Path(CHROMA_PATH).rglob("*") if f.is_file()
    ) if Path(CHROMA_PATH).exists() else 0
    print(f"💾 Storage:  {IRONMEMORY_DIR}")
    print(f"   ChromaDB: {chroma_size // 1024} KB")

    # Memory counts
    try:
        from .core.facts import count_facts
        n = count_facts()
        from ._license import FREE_MEMORY_LIMIT, is_pro
        if is_pro():
            print(f"🧮 Memories: {n} (unlimited — Pro)")
        else:
            print(f"🧮 Memories: {n} / {FREE_MEMORY_LIMIT} (Free tier)")
    except Exception:
        print("🧮 Memories: (unavailable — API key needed)")

    # Vault
    try:
        from .core.vault import vault_count
        vc = vault_count()
        print(f"🔒 Vault:    {vc} entries")
    except Exception:
        print("🔒 Vault:    (Pro only)")

    # Ollama
    from .core.organizer import is_ollama_running
    ollama = "✅ online" if is_ollama_running() else "⚠️  offline (heuristic mode)"
    print(f"🤖 Ollama:   {ollama}")

    # Memory log
    try:
        from .core.memory_log import count_log
        print(f"📖 Log:      {count_log()} classifications")
    except Exception:
        pass


def cmd_export(args):
    """Export all memories to JSON backup."""
    import json as jsonlib
    from datetime import datetime

    output = args.output or f"ironmemory-backup-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"

    print(f"[IronMemory] Exporting to {output}...")
    backup = {"version": "1.0", "timestamp": datetime.now().isoformat(), "facts": [], "raw": []}

    try:
        from .core.facts import get_all_facts
        backup["facts"] = get_all_facts()
        print(f"  ✅ {len(backup['facts'])} facts")
    except Exception as e:
        print(f"  ⚠️  facts: {e}")

    with open(output, "w", encoding="utf-8") as f:
        jsonlib.dump(backup, f, ensure_ascii=False, indent=2)
    print(f"[IronMemory] ✅ Exported to: {output}")


def cmd_import(args):
    """Import memories from JSON backup."""
    import json as jsonlib

    path = args.path
    try:
        data = jsonlib.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[IronMemory] ❌ Cannot read file: {e}")
        sys.exit(1)

    from .core.facts import add_fact
    facts = data.get("facts", [])
    print(f"[IronMemory] Importing {len(facts)} facts...")
    imported = 0
    for f in facts:
        try:
            mem = f.get("memory", str(f)) if isinstance(f, dict) else str(f)
            add_fact(mem)
            imported += 1
        except Exception:
            pass
    print(f"[IronMemory] ✅ Imported {imported}/{len(facts)} facts.")


def cmd_license(args):
    """License management."""
    if args.license_cmd == "activate":
        from ._license import activate
        result = activate(args.key)
        print(f"[IronMemory] {result['message']}")
        if result["ok"]:
            print("[IronMemory] 🎉 All Pro features unlocked!")
    elif args.license_cmd == "status":
        from ._license import validate
        lic = validate()
        tier = lic["tier"].upper()
        valid = "✅" if lic["valid"] else "❌"
        key_str = f"  Key: {lic['key'][:16]}..." if lic.get("key") else "  No key"
        print(f"[IronMemory] License: {valid} {tier}{key_str}")
        if lic["tier"] == "free":
            print("[IronMemory] Upgrade at: https://ironmemory.dev/pro")


def cmd_mcp(args):
    """Start the MCP server (stdio transport for Claude/GPT integration)."""
    from .server import main
    import asyncio
    asyncio.run(main())


def main():
    parser = argparse.ArgumentParser(
        prog="ironmemory",
        description="IronMemory — Agent-agnostic persistent AI memory",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version="IronMemory 1.0.0")
    sub = parser.add_subparsers(dest="command")

    # setup
    p_setup = sub.add_parser("setup", help="First-time setup")
    p_setup.add_argument("--api-key", help="Gemini API key")
    p_setup.set_defaults(func=cmd_setup)

    # add
    p_add = sub.add_parser("add", help="Save a memory")
    p_add.add_argument("text", nargs="*", help="Text to save (or - for stdin)")
    p_add.add_argument("--cat", help="Category override: fact|contact|task|research|document|note|api_key|sensitive|media")
    p_add.set_defaults(func=cmd_add)

    # search
    p_search = sub.add_parser("search", help="Semantic search")
    p_search.add_argument("query", nargs="+")
    p_search.add_argument("--limit", type=int, default=5)
    p_search.set_defaults(func=cmd_search)

    # recall
    p_recall = sub.add_parser("recall", help="Recall memories")
    p_recall.add_argument("topic", nargs="*", help="Optional topic filter")
    p_recall.set_defaults(func=cmd_recall)

    # doc
    p_doc = sub.add_parser("doc", help="Memorize a document file")
    p_doc.add_argument("path", help="Path to document (PDF/MD/TXT/DOCX/HTML/JSON)")
    p_doc.set_defaults(func=cmd_doc)

    # kg (alias: ingest for doc, query for kg)
    p_kg = sub.add_parser("kg", help="Knowledge graph query (Pro)")
    p_kg.add_argument("query", nargs="+")
    p_kg.add_argument("--mode", default="hybrid", choices=["naive", "local", "global", "hybrid"])
    p_kg.set_defaults(func=cmd_kg)

    # vault
    p_vault = sub.add_parser("vault", help="Encrypted vault management (Pro)")
    vault_sub = p_vault.add_subparsers(dest="vault_cmd")

    v_add = vault_sub.add_parser("add", help="Add encrypted entry")
    v_add.add_argument("data", help="Sensitive data to encrypt")
    v_add.add_argument("--name", help="Label/name for the entry")
    v_add.add_argument("--cat", help="Category: card|pin|password|account|note")
    p_vault.set_defaults(func=cmd_vault)

    v_search = vault_sub.add_parser("search", help="Search vault")
    v_search.add_argument("query", nargs="+")

    vault_sub.add_parser("list", help="List vault entries")

    v_get = vault_sub.add_parser("get", help="Get vault entry by ID")
    v_get.add_argument("entry_id")

    v_del = vault_sub.add_parser("del", help="Delete vault entry")
    v_del.add_argument("entry_id")

    # feedback
    p_fb = sub.add_parser("feedback", help="View/correct recent classifications")
    p_fb.add_argument("--cat", help="Correct last classification to this category")
    p_fb.set_defaults(func=cmd_feedback)

    # patterns
    p_pat = sub.add_parser("patterns", help="Show auto-detected patterns")
    p_pat.add_argument("--stats", action="store_true", help="Show accuracy stats")
    p_pat.set_defaults(func=cmd_patterns)

    # status
    p_status = sub.add_parser("status", help="System status")
    p_status.set_defaults(func=cmd_status)

    # export
    p_export = sub.add_parser("export", help="Export memories to JSON")
    p_export.add_argument("--output", help="Output file path")
    p_export.set_defaults(func=cmd_export)

    # import
    p_import = sub.add_parser("import", help="Import memories from JSON backup")
    p_import.add_argument("path", help="Path to backup JSON file")
    p_import.set_defaults(func=cmd_import)

    # license
    p_lic = sub.add_parser("license", help="License management")
    lic_sub = p_lic.add_subparsers(dest="license_cmd")
    l_act = lic_sub.add_parser("activate", help="Activate Pro license")
    l_act.add_argument("key", help="LemonSqueezy license key")
    lic_sub.add_parser("status", help="Show license status")
    p_lic.set_defaults(func=cmd_license)

    # mcp
    p_mcp = sub.add_parser("mcp", help="Start MCP server")
    p_mcp.set_defaults(func=cmd_mcp)

    args = parser.parse_args()
    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
