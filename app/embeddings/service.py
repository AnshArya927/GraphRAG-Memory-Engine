import numpy as np
from typing import List, Union
from sentence_transformers import SentenceTransformer
from app.config import settings
from app.core.logging import logger

class EmbeddingService:
    """
    Embedding service using local SentenceTransformers.
    Default model: 'all-MiniLM-L6-v2' (384 dims, fast, accurate, normalized for cosine similarity).
    """
    _instance = None
    _model = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(EmbeddingService, cls).__new__(cls)
            logger.info(f"Loading SentenceTransformer model: {settings.EMBEDDING_MODEL_NAME}")
            cls._model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
        return cls._instance

    @property
    def dimension(self) -> int:
        return settings.EMBEDDING_DIM

    def embed_text(self, text: str) -> np.ndarray:
        """Embeds a single string and returns normalized 1D float32 vector."""
        vec = self._model.encode(text, normalize_embeddings=True)
        return np.array(vec, dtype=np.float32)

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Embeds a batch of strings and returns normalized 2D float32 array (N, dim)."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.array(vecs, dtype=np.float32)

embedding_service = EmbeddingService()
