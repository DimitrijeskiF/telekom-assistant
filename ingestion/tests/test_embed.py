"""Query formats, and OllamaEmbedder against a fake HTTP layer (no real Ollama)."""

import json

import httpx2
import pytest
from telekom_ingestion.embed.formats import UnknownModelError, load_query_formats, query_format
from telekom_ingestion.embed.ollama import OllamaEmbedder
from telekom_ingestion.embed.provider import EmbeddingError

# --- query formats ---


def test_bge_m3_gets_the_plain_query() -> None:
    assert query_format("bge-m3").apply("Што е eSIM?") == "Што е eSIM?"


@pytest.mark.parametrize("model", ["qwen3-embedding", "qwen3-embedding:0.6b"])
def test_qwen3_gets_an_instruction_before_the_query(model: str) -> None:
    # No space after "Query:", as in the model card.
    text = query_format(model).apply("Што е eSIM?")
    assert text.startswith("Instruct: ")
    assert text.endswith("\nQuery:Што е eSIM?")


def test_braces_in_a_question_are_kept() -> None:
    assert query_format("bge-m3").apply("{query} {0}") == "{query} {0}"


def test_model_without_a_format_is_an_error() -> None:
    with pytest.raises(UnknownModelError, match=r"mystery.*models\.toml"):
        query_format("mystery:latest")


def test_every_shipped_format_contains_the_query_once() -> None:
    for template in load_query_formats().values():
        assert template.apply("QUESTION").count("QUESTION") == 1


# --- OllamaEmbedder ---


class FakeOllama:
    """Embeds "text 7" as [7.0, 1.0], or gives the same answer to every request."""

    def __init__(self, answer: httpx2.Response | httpx2.TransportError | None = None) -> None:
        self.answer = answer
        self.bodies: list[dict[str, object]] = []
        self.urls: list[str] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        self.urls.append(str(request.url))
        if isinstance(self.answer, Exception):
            raise self.answer
        if self.answer is not None:
            return self.answer
        vectors = [[float(text.split()[1]), 1.0] for text in body["input"]]
        return httpx2.Response(200, json={"model": body["model"], "embeddings": vectors})

    def embedder(self, batch_size: int = 32) -> OllamaEmbedder:
        client = httpx2.Client(transport=httpx2.MockTransport(self.handle))
        return OllamaEmbedder(
            "http://ollama.test/", "bge-m3", batch_size=batch_size, http_client=client
        )


def test_batches_keep_the_order_of_the_texts() -> None:
    ollama = FakeOllama()
    vectors = ollama.embedder(batch_size=2).embed([f"text {i}" for i in range(5)])
    assert vectors == [[float(i), 1.0] for i in range(5)]
    assert [len(body["input"]) for body in ollama.bodies] == [2, 2, 1]
    assert set(ollama.urls) == {"http://ollama.test/api/embed"}


def test_too_long_texts_are_not_cut_silently() -> None:
    ollama = FakeOllama()
    ollama.embedder().embed(["text 1"])
    assert ollama.bodies == [{"model": "bge-m3", "input": ["text 1"], "truncate": False}]


def test_no_texts_make_no_request() -> None:
    ollama = FakeOllama()
    assert ollama.embedder().embed([]) == []
    assert ollama.bodies == []


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (httpx2.Response(404, json={"error": 'model "bge-m3" not found'}), "not found"),
        (httpx2.ConnectError("connection refused"), "connection refused"),
        (httpx2.Response(200, json={"embeddings": [[1.0]]}), "1 vectors for 2 texts"),
        (httpx2.Response(200, json={"unexpected": 1}), "unexpected answer"),
        (httpx2.Response(200, text="<html>"), "unexpected answer"),
    ],
    ids=["unknown-model", "no-server", "missing-vector", "no-vectors", "no-json"],
)
def test_failures_are_embedding_errors_that_name_the_model(
    answer: httpx2.Response | httpx2.TransportError, message: str
) -> None:
    with pytest.raises(EmbeddingError, match=f"bge-m3.*{message}"):
        FakeOllama(answer).embedder().embed(["text 1", "text 2"])
