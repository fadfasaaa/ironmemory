"""
Knowledge graph layer — LightRAG with local storage (JSON + NetworkX).
Used for ingesting large documents and deep semantic recall.
Requires Pro tier.
"""
import asyncio
import os
from pathlib import Path
from .._config import get_api_key, LLM_MODEL, EMBED_MODEL, EMBED_DIM, STORAGE, ensure_dirs

LIGHTRAG_PATH = str(STORAGE / "lightrag")


def _build_rag():
    from lightrag import LightRAG, QueryParam
    from lightrag.llm.gemini import gemini_model_complete
    from lightrag.utils import EmbeddingFunc
    import numpy as np

    api_key = get_api_key()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing")
    os.environ["GOOGLE_API_KEY"] = api_key
    ensure_dirs()

    async def _embed(texts):
        from google import genai
        client = genai.Client(api_key=api_key)
        vectors = []
        for t in texts:
            clean = str(t).replace("\n", " ").replace("\r", " ").strip()
            resp = client.models.embed_content(model=EMBED_MODEL, contents=clean)
            vectors.append(resp.embeddings[0].values)
        return np.array(vectors, dtype=np.float32)

    rag = LightRAG(
        working_dir=LIGHTRAG_PATH,
        llm_model_func=gemini_model_complete,
        llm_model_name=LLM_MODEL,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMBED_DIM,
            max_token_size=8192,
            func=_embed,
        ),
    )
    return rag, QueryParam


def ingest_text(text: str, chunk_size: int = 8000, overlap: int = 500) -> bool:
    """
    Ingest text into knowledge graph.
    Auto-chunks large texts (books, long documents) with overlap for context continuity.
    Requires Pro tier.
    """
    from .._license import require_pro
    require_pro("knowledge graph")

    if len(text) <= chunk_size:
        try:
            rag, _ = _build_rag()
            async def _run():
                await rag.initialize_storages()
                await rag.ainsert(text)
            asyncio.run(_run())
            return True
        except Exception as e:
            print(f"[KG ingest error] {e}")
            return False

    # Large text — chunking with overlap
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            boundary = text.rfind('\n', end - 200, end)
            if boundary == -1:
                boundary = text.rfind('. ', end - 200, end)
            if boundary != -1:
                end = boundary + 1
        chunks.append(text[start:end])
        start = end - overlap

    total = len(chunks)
    print(f"[KG] Large text: {len(text):,} chars → {total} chunks")

    try:
        rag, _ = _build_rag()
        async def _run_chunks():
            await rag.initialize_storages()
            for i, chunk in enumerate(chunks, 1):
                print(f"[KG] Ingesting chunk {i}/{total} ({len(chunk):,} chars)...")
                await rag.ainsert(chunk)
        asyncio.run(_run_chunks())
        print(f"[KG] ✅ {total} chunks ingested into knowledge graph.")
        return True
    except Exception as e:
        print(f"[KG ingest error] {e}")
        return False


def query_kg(query: str, mode: str = "hybrid") -> str:
    """Query the knowledge graph. mode: naive/local/global/hybrid"""
    from .._license import require_pro
    require_pro("knowledge graph")

    try:
        rag, QueryParam = _build_rag()
        async def _run():
            await rag.initialize_storages()
            return await rag.aquery(query, param=QueryParam(mode=mode))
        result = asyncio.run(_run())
        return result or ""
    except Exception as e:
        return f"[KG error] {e}"
