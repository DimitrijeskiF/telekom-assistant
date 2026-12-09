"""The router eval: the labeled set, the metrics, the report and main(). No model is called."""

from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from ai_service.llm.provider import LLMError
from ai_service.llm.types import ChatResult, Message
from ai_service.prompts import Prompt
from ai_service.router import evaluate
from ai_service.router.evaluate import (
    LabeledItem,
    Prediction,
    load_labeled,
    parse_labeled,
    render_markdown,
    summarize,
)
from ai_service.router.schema import INTENTS, RouteDecision
from pydantic import BaseModel, ValidationError

SHIPPED = Path(__file__).resolve().parents[3] / "evals/router/labeled.yaml"
PROMPT = Prompt(name="router", version="v1", text="ROUTE")
RUN_AT = datetime(2026, 12, 9, 14, tzinfo=UTC)


def item_data(id_: str, **overrides: str) -> dict[str, str]:
    return {"id": id_, "text": f"{id_} text", "intent": "billing", "lang": "mk"} | overrides


def item(id_: str, **overrides: str) -> LabeledItem:
    return LabeledItem.model_validate(item_data(id_, **overrides))


def decision(intent: str, language: str, confidence: float) -> RouteDecision:
    return RouteDecision.model_validate(
        {"intent": intent, "language": language, "confidence": confidence}
    )


def as_yaml(*items: dict[str, str]) -> str:
    return yaml.safe_dump({"items": list(items)}, allow_unicode=True)


# --- labeled set ---


def test_parses_items_in_file_order() -> None:
    text = as_yaml(item_data("a"), item_data("b", intent="greeting", lang="sq", note="short"))

    assert parse_labeled(text) == [item("a"), item("b", intent="greeting", lang="sq", note="short")]


@pytest.mark.parametrize(
    "text",
    [
        as_yaml(item_data("a", intent="refund")),
        as_yaml(item_data("a", lang="de")),
        as_yaml(item_data("a", expected="billing")),
        as_yaml(item_data("a", text="")),
        as_yaml(item_data("a"), item_data("a")),
        as_yaml(),
        "",
    ],
    ids=[
        "unknown-intent",
        "unknown-lang",
        "unknown-key",
        "empty-text",
        "duplicate-id",
        "no-items",
        "empty-file",
    ],
)
def test_rejects_invalid_labeled_sets(text: str) -> None:
    with pytest.raises(ValidationError):
        parse_labeled(text)


def test_shipped_set_is_balanced_across_intents_and_languages() -> None:
    items = load_labeled(SHIPPED)

    assert len(items) == 40
    assert Counter(i.intent for i in items) == dict.fromkeys(INTENTS, 5)
    assert Counter(i.lang for i in items) == {"mk": 16, "sq": 12, "en": 12}


# --- metrics and report ---

PREDICTIONS = [
    Prediction(item("right"), decision("billing", "mk", 0.9)),
    Prediction(item("wrong-intent", intent="technical"), decision("billing", "mk", 0.8)),
    Prediction(item("wrong-lang", intent="greeting", lang="en"), decision("greeting", "mk", 0.7)),
]


def test_summary_counts_accuracy_confusion_and_confidence() -> None:
    summary = summarize(PREDICTIONS)

    assert (summary.total, summary.intent_right, summary.lang_right) == (3, 2, 2)
    assert summary.confidence_right == pytest.approx(0.8)  # (0.9 + 0.7) / 2
    assert summary.confidence_wrong == pytest.approx(0.8)
    assert summary.confusion == {
        ("billing", "billing"): 1,
        ("technical", "billing"): 1,
        ("greeting", "greeting"): 1,
    }


def test_confidence_is_none_without_wrong_decisions() -> None:
    assert summarize(PREDICTIONS[:1]).confidence_wrong is None


def test_report_has_accuracy_confusion_table_and_failures() -> None:
    report = render_markdown(PROMPT, "llama3.1:8b", PREDICTIONS, RUN_AT)

    assert report.startswith("# Router eval: router v1\n")
    assert "- Model: llama3.1:8b\n- Temperature: 0\n" in report
    assert "- Intent: 2/3 (67%)\n- Language: 2/3 (67%)\n" in report
    assert "- Mean confidence: 0.80 when the intent is right, 0.80 when it is wrong\n" in report
    assert f"| expected | {' | '.join(INTENTS)} |\n" in report
    # Columns in INTENTS order: billing, plan_change, technical, ...
    assert "| technical | 1 | · | · | · | · | · | · | · |\n" in report
    assert "## Failures (2)\n" in report
    assert (
        "| wrong-intent | wrong-intent text | technical / mk | billing / mk | 0.80 |  |\n" in report
    )
    assert "| wrong-lang | wrong-lang text | greeting / en | greeting / mk | 0.70 |  |\n" in report
    assert "| right |" not in report


def test_report_without_failures() -> None:
    predictions = [Prediction(item("a"), decision("billing", "mk", 1.0))]

    report = render_markdown(PROMPT, "m", predictions, RUN_AT)

    assert "## Failures (0)\n\nNone.\n" in report
    assert "- Mean confidence: 1.00 when the intent is right, n/a when it is wrong\n" in report


def test_failure_text_with_a_pipe_does_not_break_the_table() -> None:
    predictions = [Prediction(item("a", text="a | b"), decision("greeting", "mk", 1.0))]

    assert "| a | a \\| b | billing / mk |" in render_markdown(PROMPT, "m", predictions, RUN_AT)


# --- main ---


class FakeProvider:
    """Answers every routing call with the same decision, or raises the given LLMError."""

    def __init__(self, answer: RouteDecision | LLMError) -> None:
        self._answer = answer
        self.texts: list[str] = []

    def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> ChatResult:
        raise AssertionError("the router only uses chat_structured")

    def chat_structured[ModelT: BaseModel](
        self,
        messages: Sequence[Message],
        response_model: type[ModelT],
        *,
        max_tokens: int | None = None,
    ) -> ModelT:
        self.texts.append(messages[-1].content)
        if isinstance(self._answer, LLMError):
            raise self._answer
        return response_model.model_validate(self._answer.model_dump())


@pytest.fixture
def labeled_file(tmp_path: Path) -> Path:
    path = tmp_path / "labeled.yaml"
    path.write_text(
        as_yaml(item_data("a"), item_data("b", intent="greeting", lang="en")), encoding="utf-8"
    )
    return path


def run_main(monkeypatch: pytest.MonkeyPatch, provider: FakeProvider, *args: Path) -> int:
    for name in (
        "ROUTER_PROMPT_VERSION",
        "LLM_MODEL",
        "LLM_CONTEXT_WINDOW",
        "LLM_MAX_OUTPUT_TOKENS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(evaluate, "get_provider", lambda _settings: provider)
    return evaluate.main([str(a) for a in args])


def test_main_prints_and_writes_the_report_named_after_the_router_version(
    tmp_path: Path,
    labeled_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    provider = FakeProvider(decision("billing", "mk", 0.9))
    results_dir = tmp_path / "results"  # does not exist yet

    assert run_main(monkeypatch, provider, labeled_file, results_dir) == 0

    report = (results_dir / "v1.md").read_text(encoding="utf-8")
    assert report.startswith("# Router eval: router v1\n")
    assert "- Intent: 1/2 (50%)\n" in report
    assert provider.texts == ["a text", "b text"]
    captured = capsys.readouterr()
    assert report in captured.out
    assert f"wrote {results_dir / 'v1.md'}" in captured.out
    assert "[2/2] b: billing / mk MISS" in captured.err


def test_main_keeps_the_previous_report_when_a_call_fails(
    tmp_path: Path,
    labeled_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    previous = tmp_path / "v1.md"
    previous.write_text("previous run", encoding="utf-8")

    exit_code = run_main(
        monkeypatch, FakeProvider(LLMError("Ollama is down")), labeled_file, tmp_path
    )

    assert exit_code == 1
    assert previous.read_text(encoding="utf-8") == "previous run"
    assert "error: item a failed, nothing written: Ollama is down" in capsys.readouterr().err


def test_main_reports_an_unknown_router_version(
    tmp_path: Path,
    labeled_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    provider = FakeProvider(decision("billing", "mk", 0.9))
    monkeypatch.setattr(evaluate, "get_provider", lambda _settings: provider)
    monkeypatch.setenv("ROUTER_PROMPT_VERSION", "v999")

    assert evaluate.main([str(labeled_file), str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "no prompt router v999" in err
    assert "(see ROUTER_PROMPT_VERSION in .env.example)" in err
    assert provider.texts == []
