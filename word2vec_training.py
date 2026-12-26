"""
src/word2vec_training.py
Backward-compatible facade forwarding calls to src.stage02.word2vec_models.
"""

from typing import List, Dict, Any, Tuple
from gensim.models import Word2Vec
from src.stage02.word2vec_models import LegalWord2VecTrainer


def train_word2vec_models(
    sentence_tokens: List[List[str]],
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 5,
    epochs: int = 10,
    workers: int = 4
) -> Tuple[Word2Vec, Word2Vec, Dict[str, Any]]:
    trainer = LegalWord2VecTrainer(
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        epochs=epochs,
        workers=workers
    )
    metrics = trainer.train_models(sentence_tokens)
    return trainer.cbow_model, trainer.skipgram_model, metrics
