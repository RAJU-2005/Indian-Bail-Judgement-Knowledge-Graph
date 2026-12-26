"""
src/preprocessing.py
Backward-compatible facade forwarding calls to the canonical modular src/stage02 implementation.
"""

from typing import List, Dict, Any, Tuple
from src.stage02.cleaning import normalize_unicode, clean_whitespace, clean_legal_text
from src.stage02.sentence_segmentation import LegalSentenceSegmenter
from src.stage02.legal_tokenizers import HybridLegalTokenizer, CustomLegalTokenizer
from src.stage02.lemmatization import LegalLemmatizer
from src.stage02.pipeline import preprocess_judgment, LegalPipelineResult, PreprocessingPipeline


def normalize_unicode_and_whitespace(text: str) -> str:
    norm = normalize_unicode(text)
    return clean_whitespace(norm)


def segment_sentences(text: str, doc_id: str = "doc_unknown") -> List[Dict[str, Any]]:
    segmenter = LegalSentenceSegmenter()
    return segmenter.segment(text, doc_id=doc_id)


def tokenize_legal_text(text: str, lowercase: bool = False) -> List[str]:
    tok = HybridLegalTokenizer()
    tokens = tok.tokenize(text)
    if lowercase:
        return [t.lower() for t in tokens]
    return tokens


def lemmatize_tokens(tokens: List[str]) -> List[str]:
    lemmatizer = LegalLemmatizer()
    res = lemmatizer.lemmatize_nltk(tokens)
    return [r["lemma_nltk"] for r in res]


class LegalTextPreprocessor:
    """Backward-compatible OOP wrapper."""
    def __init__(self):
        self.pipeline = PreprocessingPipeline()

    def normalize(self, text: str) -> str:
        return normalize_unicode_and_whitespace(text)

    def segment_sentences(self, text: str, doc_id: str = "doc") -> List[Dict[str, Any]]:
        return self.pipeline.segmenter.segment(text, doc_id=doc_id)

    def tokenize(self, text: str) -> List[str]:
        return self.pipeline.tokenizer.tokenize(text)
