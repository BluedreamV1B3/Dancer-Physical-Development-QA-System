"""
Embedding helpers with an offline-safe local fallback.
"""

from __future__ import annotations

import hashlib
import math
import re

from config import (
    EMBEDDING_MODEL,
    LOCAL_EMBEDDING_DIMENSIONS,
    OPENAI_API_KEY,
    RESOLVED_EMBEDDING_BACKEND,
)

try:  # pragma: no cover - exercised only when optional dependency is installed
    from openai import OpenAI
except ImportError:  # pragma: no cover - offline mode does not require the package
    OpenAI = None


TOKEN_PATTERN = re.compile(r"[a-z0-9']+")
_openai_client = OpenAI(api_key=OPENAI_API_KEY) if OpenAI and OPENAI_API_KEY else None


def get_embedding(text: str) -> list[float]:
    """Return an embedding vector, falling back to a deterministic local encoder."""
    if RESOLVED_EMBEDDING_BACKEND == "openai" and _openai_client is not None:
        try:
            response = _openai_client.embeddings.create(
                input=text,
                model=EMBEDDING_MODEL,
            )
            return response.data[0].embedding
        except Exception:
            pass

    return get_local_embedding(text)


def get_local_embedding(text: str, dimensions: int = LOCAL_EMBEDDING_DIMENSIONS) -> list[float]:
    """
    Deterministic hashed token embedding.

    It is not semantically rich like a hosted embedding model, but it is
    sufficient for local lexical retrieval and keeps the project runnable offline.
    """
    vector = [0.0] * dimensions
    tokens = TOKEN_PATTERN.findall(text.lower())

    if not tokens:
        return vector

    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        weight = 1.0 + (digest[4] / 255.0)
        vector[index] += weight

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector

    return [value / norm for value in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0

    return sum(a * b for a, b in zip(left, right))


def describe_embedding_backend() -> str:
    if RESOLVED_EMBEDDING_BACKEND == "openai" and _openai_client is not None:
        return f"openai:{EMBEDDING_MODEL}"
    return f"local-hash:{LOCAL_EMBEDDING_DIMENSIONS}"
