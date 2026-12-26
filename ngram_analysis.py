"""
src/ngram_analysis.py
Backward-compatible facade forwarding calls to src.stage02.ngrams and src.stage02.text_representation.
"""

from typing import List, Dict, Tuple, Any
import pandas as pd
from src.stage02.ngrams import compute_sentence_bounded_ngrams, extract_corpus_ngrams
from src.stage02.text_representation import LegalTextVectorizer


def compute_ngrams(tokens: List[str], n: int) -> List[str]:
    return compute_sentence_bounded_ngrams(tokens, n)


def extract_ngram_frequencies(corpus_token_lists: List[List[str]], n: int, top_k: int = 100) -> pd.DataFrame:
    res = extract_corpus_ngrams(corpus_token_lists, n=n, top_k=top_k)
    return res["top_dataframe"]


def fit_tfidf_experiment(
    train_texts: List[str],
    ngram_range: Tuple[int, int] = (1, 2),
    max_features: int = 10000,
    sublinear_tf: bool = True
) -> Tuple[Any, Any, Dict[str, Any]]:
    vectorizer = LegalTextVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=sublinear_tf
    )
    metrics = vectorizer.fit_train(train_texts)
    bow_mat, tfidf_mat = vectorizer.transform(train_texts)
    return vectorizer.tfidf_vectorizer, tfidf_mat, metrics
