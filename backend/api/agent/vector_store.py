"""
FAISS vector store (IndexIDMap over IndexFlatIP).
Uses DB primary keys as FAISS IDs for direct chunk lookup.
"""

import os
import numpy as np
import faiss
from django.conf import settings

from .embeddings import EMBEDDING_DIM

FAISS_DIR = os.path.join(settings.BASE_DIR, 'faiss_data')
INDEX_PATH = os.path.join(FAISS_DIR, 'index.faiss')

_index = None


def _get_index() -> faiss.IndexIDMap:
    global _index
    if _index is None:
        os.makedirs(FAISS_DIR, exist_ok=True)
        if os.path.exists(INDEX_PATH):
            _index = faiss.read_index(INDEX_PATH)
        else:
            flat = faiss.IndexFlatIP(EMBEDDING_DIM)
            _index = faiss.IndexIDMap(flat)
    return _index


def _save_index():
    faiss.write_index(_get_index(), INDEX_PATH)


def add_vectors(vectors: np.ndarray, ids: list[int]):
    """Add (vectors, ids) to the index and persist to disk."""
    index = _get_index()
    ids_array = np.array(ids, dtype=np.int64)
    index.add_with_ids(vectors, ids_array)
    _save_index()


def search(query_vector: np.ndarray, top_k: int = 5) -> list[int]:
    """Return up to top_k chunk DB PKs closest to query_vector."""
    index = _get_index()
    if index.ntotal == 0:
        return []
    k = min(top_k, index.ntotal)
    _, ids = index.search(query_vector, k)
    return [int(i) for i in ids[0] if i != -1]


def remove_vectors(ids: list[int]):
    """Remove vectors by DB PKs and persist."""
    index = _get_index()
    ids_array = np.array(ids, dtype=np.int64)
    index.remove_ids(ids_array)
    _save_index()


def reset_index():
    """Delete all vectors and the index file (used for testing)."""
    global _index
    _index = None
    if os.path.exists(INDEX_PATH):
        os.remove(INDEX_PATH)
