"""
Universal document text extractor.
Supports: PDF, Markdown, TXT, JSON, HTML, DOCX.
"""
from pathlib import Path


def extract_text(path):
    """
    Extract text from any supported document.
    Returns (text, metadata) where metadata contains file info.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")

    suffix = p.suffix.lower()
    meta = {
        "filename": p.name,
        "path": str(p),
        "type": suffix.lstrip(".") or "unknown",
        "size_kb": round(p.stat().st_size / 1024, 1),
    }

    if suffix == ".pdf":
        text = _extract_pdf(p)
    elif suffix in {".md", ".txt", ".rst", ".log", ".csv"}:
        text = p.read_text(encoding="utf-8", errors="replace")
    elif suffix == ".json":
        import json
        data = json.loads(p.read_text(encoding="utf-8"))
        text = json.dumps(data, ensure_ascii=False, indent=2)
    elif suffix in {".html", ".htm"}:
        text = _extract_html(p)
    elif suffix == ".docx":
        text = _extract_docx(p)
    else:
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            raise ValueError(f"Unsupported format: {suffix} ({e})")

    meta["chars"] = len(text)
    meta["words"] = len(text.split())
    return text.strip(), meta


def _extract_pdf(p: Path) -> str:
    try:
        import fitz  # PyMuPDF — best quality
        doc = fitz.open(str(p))
        pages = []
        for i, page in enumerate(doc):
            txt = page.get_text("text")
            if txt.strip():
                pages.append(f"[Page {i+1}]\n{txt}")
        doc.close()
        return "\n\n".join(pages)
    except ImportError:
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(p))
            return "\n\n".join(
                f"[Page {i+1}]\n{page.extract_text() or ''}"
                for i, page in enumerate(reader.pages)
            )
        except ImportError:
            raise ImportError("Install PyMuPDF: pip install pymupdf")


def _extract_html(p: Path) -> str:
    raw = p.read_text(encoding="utf-8", errors="replace")
    import re
    text = re.sub(r'<[^>]+>', ' ', raw)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def _extract_docx(p: Path) -> str:
    try:
        import docx
        doc = docx.Document(str(p))
        return "\n".join(para.text for para in doc.paragraphs if para.text.strip())
    except ImportError:
        raise ImportError("Install python-docx: pip install python-docx")
