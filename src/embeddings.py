"""Load a local sentence embedding model and compare words semantically."""

from __future__ import annotations

from functools import lru_cache
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

Embedding: TypeAlias = NDArray[np.float32]
RankedWord: TypeAlias = tuple[str, int]
MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _load_model() -> SentenceTransformer:
    """Load the configured model once; later calls reuse the cached instance."""
    return SentenceTransformer(MODEL_NAME, device="cpu")


class EmbeddingService:
    """Encode text and rank words using scaled cosine distance scores."""

    def __init__(self) -> None:
        """Get the shared CPU model, downloading it on first use if needed."""
        self._model = _load_model()

    def encode(self, text: str | list[str]) -> Embedding:
        """Encode one string or a list of strings as normalized 384-D vectors."""
        if isinstance(text, str):
            texts = [text]
        else:
            texts = text
        if not texts or any(not item.strip() for item in texts):
            raise ValueError("Text must contain a non-empty word or list of words.")

        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    @staticmethod
    def cosine_similarity(first: Embedding, second: Embedding) -> float:
        """Return cosine similarity for normalized vectors using their dot product."""
        if first.shape != second.shape:
            raise ValueError("Embeddings must have the same dimensions.")
        return float(np.dot(first, second))

    def rank_words(self, target: str, candidates: list[str]) -> list[RankedWord]:
        """Return candidates with rounded (1 - cosine similarity) * 1000 scores.

        Lower scores indicate candidates that are more similar to the target.
        """
        if not target.strip():
            raise ValueError("Target word cannot be empty.")
        clean_candidates = [word.strip() for word in candidates if word.strip()]
        if not clean_candidates:
            raise ValueError("Provide at least one non-empty candidate word.")

        vectors = self.encode([target, *clean_candidates])
        target_vector = vectors[0]
        ranked = [
            (word, (1.0 - self.cosine_similarity(target_vector, vector)) * 1000)
            for word, vector in zip(clean_candidates, vectors[1:])
        ]
        ranked.sort(key=lambda result: result[1])
        return [(word, round(score)) for word, score in ranked]
