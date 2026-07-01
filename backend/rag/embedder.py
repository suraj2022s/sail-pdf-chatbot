from functools import lru_cache
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from backend.config import get_settings


@lru_cache(maxsize=1)
def _model():
    return SentenceTransformer(get_settings().embed_model)

def embed_texts(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    model = _model()
    embs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    if isinstance(embs, np.ndarray):
        embs = embs.tolist()
    return embs
