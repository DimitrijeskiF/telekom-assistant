"""EmbeddingProvider for Ollama, through its own API (/api/embed)."""

from collections.abc import Sequence
from itertools import batched

import httpx2
from pydantic import BaseModel, ValidationError

from telekom_ingestion.embed.provider import EmbeddingError

DEFAULT_BATCH_SIZE = 32
# Read: one whole batch, and for the first one also loading the model.
_TIMEOUT = httpx2.Timeout(120.0, connect=5.0)


class _EmbedResponse(BaseModel):
    embeddings: list[list[float]]


class OllamaEmbedder:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        http_client: httpx2.Client | None = None,
    ) -> None:
        """`base_url` is OLLAMA_BASE_URL. `http_client` lets tests plug in a fake transport."""
        self._url = f"{base_url.rstrip('/')}/api/embed"
        self._model = model
        self._batch_size = batch_size
        self._client = http_client or httpx2.Client(timeout=_TIMEOUT)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [
            vector
            for batch in batched(texts, self._batch_size)
            for vector in self._embed_batch(batch)
        ]

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        # truncate: by default Ollama silently cuts a text that is over the model's context.
        body = {"model": self._model, "input": list(texts), "truncate": False}
        try:
            response = self._client.post(self._url, json=body)
        except httpx2.HTTPError as exc:
            raise self._error(f"{type(exc).__name__}: {exc}") from exc
        if not response.is_success:
            raise self._error(f"HTTP {response.status_code}: {response.text[:300]}")
        try:
            vectors = _EmbedResponse.model_validate_json(response.content).embeddings
        except ValidationError as exc:
            raise self._error(f"unexpected answer: {response.text[:300]}") from exc
        if len(vectors) != len(texts):
            raise self._error(f"{len(vectors)} vectors for {len(texts)} texts")
        return vectors

    def _error(self, reason: str) -> EmbeddingError:
        return EmbeddingError(f"embedding with {self._model} failed: {reason}")
