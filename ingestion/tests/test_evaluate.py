"""The embedding evaluation: the question file, the metrics on hand-made rankings, and main() with a
fake embedder. No model is called."""

import re
from collections.abc import Sequence
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from telekom_docs.__main__ import DOCS_DIR
from telekom_docs.build import MANIFEST_FILE
from telekom_docs.model import load_manifest
from telekom_ingestion.embed.provider import EmbeddingError
from telekom_ingestion.evaluate import __main__ as evaluate
from telekom_ingestion.evaluate.golden import check_doc_ids, parse_golden
from telekom_ingestion.evaluate.metrics import first_hit_rank, mrr, rank_by_cosine, recall_at

MANIFEST = DOCS_DIR / MANIFEST_FILE


def item_data(id_: str, **overrides: object) -> dict[str, object]:
    return {
        "id": id_,
        "question": f"{id_}?",
        "language": "mk",
        "script": "cyrillic",
        "expected_doc_ids": ["faq-sim-lost"],
    } | overrides


def as_yaml(*items: dict[str, object]) -> str:
    return yaml.safe_dump({"items": list(items)}, allow_unicode=True)


# --- question file ---


def test_parses_questions_in_file_order() -> None:
    items = parse_golden(as_yaml(item_data("a"), item_data("b", script="latin", note="typo")))
    assert [item.id for item in items] == ["a", "b"]
    assert items[1].note == "typo"


@pytest.mark.parametrize(
    "text",
    [
        as_yaml(item_data("a", language="de")),
        as_yaml(item_data("a", script="greek")),
        as_yaml(item_data("a", question="")),
        as_yaml(item_data("a", expected_doc_ids=[])),
        as_yaml(item_data("a", expected="faq-sim-lost")),
        as_yaml(item_data("a"), item_data("a")),
        as_yaml(),
        "",
    ],
    ids=[
        "unknown-language",
        "unknown-script",
        "empty-question",
        "no-expected-doc",
        "unknown-key",
        "duplicate-id",
        "no-items",
        "empty-file",
    ],
)
def test_rejects_invalid_question_files(text: str) -> None:
    with pytest.raises(ValidationError):
        parse_golden(text)


def test_unknown_doc_ids_are_all_reported_with_their_question() -> None:
    items = parse_golden(
        as_yaml(
            item_data("ok"),
            item_data("a", expected_doc_ids=["faq-sim-lost", "faq-sim-lots"]),
            item_data("b", expected_doc_ids=["nope"]),
        )
    )
    with pytest.raises(ValueError, match=r"a: faq-sim-lots.*\n.*b: nope"):
        check_doc_ids(items, load_manifest(MANIFEST))


def test_question_that_only_private_documents_answer_is_an_error() -> None:
    documents = load_manifest(MANIFEST)
    private = "contract-pelister-soft"
    check_doc_ids(
        parse_golden(as_yaml(item_data("a", expected_doc_ids=[private, "faq-sim-lost"]))), documents
    )
    with pytest.raises(ValueError, match="a: no expected document is public"):
        check_doc_ids(parse_golden(as_yaml(item_data("a", expected_doc_ids=[private]))), documents)


# --- metrics ---


@pytest.mark.parametrize(
    ("ranking", "expected", "rank"),
    [
        (["a", "b", "c"], {"a"}, 1),
        (["b", "b", "a", "a"], {"a"}, 3),  # chunks are counted, not documents
        (["x", "b", "a"], {"a", "b"}, 2),  # any expected document is a hit
    ],
)
def test_rank_of_the_first_hit(ranking: list[str], expected: set[str], rank: int) -> None:
    assert first_hit_rank(ranking, expected) == rank


def test_ranking_without_an_expected_document_is_an_error() -> None:
    with pytest.raises(ValueError, match="not in the ranking"):
        first_hit_rank(["a"], {"b"})


def test_recall_at_5_counts_ranks_up_to_5() -> None:
    assert recall_at(5, [1, 5, 6, 40]) == 0.5


def test_mrr_is_the_mean_of_one_over_rank_and_is_not_cut_at_5() -> None:
    assert mrr([1, 2, 10]) == pytest.approx((1 + 0.5 + 0.1) / 3)


def test_ranking_is_by_angle_and_ignores_vector_length() -> None:
    ranked = rank_by_cosine([1.0, 0.0], [[100.0, 100.0], [0.1, 0.0], [-1.0, 0.0]])
    assert [index for index, _ in ranked] == [1, 0, 2]
    assert [score for _, score in ranked] == pytest.approx([1.0, 0.5**0.5, -1.0])


def test_equal_scores_keep_the_order_of_the_chunks() -> None:
    ranked = rank_by_cosine([1.0, 0.0], [[0.0, 1.0], [2.0, 0.0], [1.0, 0.0]])
    assert [index for index, _ in ranked] == [1, 2, 0]


# --- main ---


class FakeEmbedder:
    """Gives every text the same vector, so all chunks tie and keep the order of the documents.
    Fails for the tag "broken"."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if self.model.endswith(":broken"):
            raise EmbeddingError("Ollama is down")
        self.calls.append(list(texts))
        return [[0.1, 1.0] for _ in texts]


@pytest.fixture
def embedders(monkeypatch: pytest.MonkeyPatch) -> dict[str, FakeEmbedder]:
    created: dict[str, FakeEmbedder] = {}
    for name in ("CHUNK_MAX_TOKENS", "CHUNK_OVERLAP_TOKENS"):
        monkeypatch.delenv(name, raising=False)

    def create(model: str) -> FakeEmbedder:
        return created.setdefault(model, FakeEmbedder(model))

    monkeypatch.setattr(evaluate, "get_embedder", create)
    return created


@pytest.fixture
def golden_file(tmp_path: Path) -> Path:
    path = tmp_path / "v0.yaml"
    path.write_text(
        as_yaml(
            # The first and the last public document of the manifest.
            item_data("last", question="a | b", expected_doc_ids=["ts-router-restart-sq"]),
            item_data(
                "first",
                question="When is the bill due?",
                language="en",
                script="latin",
                expected_doc_ids=["faq-bill-due-date"],
            ),
        ),
        encoding="utf-8",
    )
    return path


def run(golden: Path, results: Path, models: str) -> int:
    return evaluate.main([str(golden), str(MANIFEST), str(results), "--models", models])


def test_report_has_the_metrics_splits_and_misses(
    tmp_path: Path, golden_file: Path, embedders: dict[str, FakeEmbedder]
) -> None:
    assert run(golden_file, tmp_path / "results", "bge-m3") == 0
    report = (tmp_path / "results" / "v0-bge-m3.md").read_text(encoding="utf-8")
    assert "- Vector dimension: 2\n" in report
    assert "- Questions: 2 (v0.yaml)\n" in report
    assert re.search(r"^- Embedding time: \d+\.\d ms per chunk", report, flags=re.MULTILINE)
    assert re.search(r"^\| All \| 1/2 \(50%\) \| 0\.50 \|$", report, flags=re.MULTILINE)
    assert "| Language: en | 1/1 (100%) | 1.00 |\n" in report
    assert "| Script: cyrillic | 0/1 (0%) |" in report
    assert "Language: sq" not in report
    assert "## Misses (1)" in report
    assert re.search(
        r"^\| last \| a \\\| b \| mk / cyrillic \| ts-router-restart-sq "
        r"\| faq-bill-due-date v1 \(1\.00\) \| \d+ \|",
        report,
        flags=re.MULTILINE,
    )


def test_only_questions_get_the_instruction_and_only_public_chunks_are_embedded(
    tmp_path: Path, golden_file: Path, embedders: dict[str, FakeEmbedder]
) -> None:
    assert run(golden_file, tmp_path, "qwen3-embedding:0.6b") == 0
    questions, chunks = embedders["qwen3-embedding:0.6b"].calls
    assert len(questions) == 2
    assert all(text.startswith("Instruct: ") for text in questions)
    assert len(chunks) > 100
    assert not any("Instruct: " in text for text in chunks)
    assert not any("Pelister Soft" in text or "Vardar Logistika" in text for text in chunks)
    assert (tmp_path / "v0-qwen3-embedding-0.6b.md").exists()


def test_several_models_get_a_report_each_and_a_comparison(
    tmp_path: Path,
    golden_file: Path,
    embedders: dict[str, FakeEmbedder],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run(golden_file, tmp_path, "bge-m3, qwen3-embedding") == 0
    assert {path.name for path in tmp_path.glob("*.md")} == {
        "v0-bge-m3.md",
        "v0-qwen3-embedding.md",
    }
    out = capsys.readouterr().out
    assert "| bge-m3 | 1/2 (50%) | 0.50 | 2 |" in out
    assert "| qwen3-embedding | 1/2 (50%) | 0.50 | 2 |" in out


@pytest.mark.parametrize(
    ("models", "message"),
    [("bge-m3,qwen3-embedding:broken", "Ollama is down"), ("bge-m3,mystery", "mystery")],
)
def test_a_failing_model_writes_nothing(
    tmp_path: Path,
    golden_file: Path,
    embedders: dict[str, FakeEmbedder],
    capsys: pytest.CaptureFixture[str],
    models: str,
    message: str,
) -> None:
    previous = tmp_path / "v0-bge-m3.md"
    previous.write_text("previous run", encoding="utf-8")
    assert run(golden_file, tmp_path, models) == 1
    assert previous.read_text(encoding="utf-8") == "previous run"
    assert message in capsys.readouterr().err


def test_missing_question_file_is_a_clear_error(
    tmp_path: Path, embedders: dict[str, FakeEmbedder], capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(tmp_path / "v0.yaml", tmp_path, "bge-m3") == 1
    assert "v0.yaml" in capsys.readouterr().err
    assert embedders == {}
