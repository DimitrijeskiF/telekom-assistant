"""The interface that code depends on to embed text. Providers live next to it, so another one
(Bedrock) needs no change in the callers."""

from collections.abc import Sequence
from typing import Protocol


class EmbeddingError(RuntimeError):
    """An embedding call failed. Providers wrap the errors of their client in this."""


class EmbeddingProvider(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in the same order. Raises EmbeddingError."""
        ...
