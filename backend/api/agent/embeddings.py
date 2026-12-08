"""
Sentence-transformer embeddings (all-MiniLM-L6-v2, 384-dim, float32).
Singleton model loaded once per process.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = 'all-MiniLM-L6-v2'
EMBEDDING_DIM = 384

_model = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a list of strings → float32 ndarray of shape (n, 384)."""
    model = _get_model()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.astype(np.float32)


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string → float32 ndarray of shape (1, 384)."""
    return embed_texts([query])
