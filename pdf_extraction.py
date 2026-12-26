"""
src/pdf_extraction.py
Backward-compatible adapter delegating to modular src.stage01 engine.
"""

from pathlib import Path
from typing import Dict, Any, Optional

from src.stage01.discovery import calculate_sha256
from src.stage01.quality import assess_text_purity
from src.stage01.pipeline import extract_judgment


def assess_text_quality(text: str) -> Dict[str, Any]:
    """Compatibility wrapper around assess_text_purity."""
    return assess_text_purity(text)


def extract_pdf_document(pdf_path: Path, doc_id: Optional[str] = None) -> Dict[str, Any]:
    """Compatibility wrapper delegating to extract_judgment."""
    return extract_judgment(pdf_path, doc_id=doc_id)


def extract_text_from_pdf(pdf_path: Any, doc_id: Any = None) -> Dict[str, Any]:
    """Convenience alias accepting string or Path."""
    p = Path(pdf_path)
    d_id = doc_id or p.stem.lower()
    return extract_judgment(p, doc_id=d_id)
