"""The prompt-check runner: parsing questions, the shipped smoke set, running against a fake
LLMProvider, the markdown report and main(). No model is called."""

from collections import Counter
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from ai_service import prompt_check
from ai_service.llm.provider import LLMError
from ai_service.llm.types import ChatResult, Message, StreamEvent, ToolSpec, Usage
from ai_service.prompt_check import (
    Answer,
    Question,
    load_questions,
    parse_questions,
    render_markdown,
    run_questions,
)
from ai_service.prompts import Prompt
from pydantic import ValidationError

SHIPPED_QUESTIONS = Path(__file__).resolve().parents[3] / "evals/prompt_smoke/questions.yaml"
PROMPT = Prompt(name="support", version="v1", text="SYS")


class FakeProvider:
    """Answers "answer N" to the Nth call and records the messages and temperature of every call.
    The call numbered `fail_on` raises LLMError instead. The questions go through ChatSession,
    which streams: stream() yields chat()'s whole reply as one chunk, then the result."""

    def __init__(self, fail_on: int | None = None) -> None:
        self.calls: list[list[Message]] = []
        self.temperatures: list[float] = []
        self._fail_on = fail_on

    def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> ChatResult:
        assert tools is None  # the smoke check asks without tools
        self.calls.append(list(messages))
        self.temperatures.append(temperature)
        if len(self.calls) == self._fail_on:
            raise LLMError("Ollama is down")
        return result(f"answer {len(self.calls)}", 10, 5, 100.0)

    def stream(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> Iterator[StreamEvent]:
        reply = self.chat(messages, temperature=temperature, max_tokens=max_tokens, tools=tools)
        yield reply.content
        yield reply


def result(content: str, input_tokens: int, output_tokens: int, latency_ms: float) -> ChatResult:
    return ChatResult(
        content=content,
        model="fake-model",
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
        latency_ms=latency_ms,
    )


def question_data(id_: str, **overrides: str) -> dict[str, str]:
    data = {"id": id_, "lang": "en", "kind": "language", "text": f"{id_}?", "expect": "Helps."}
    return data | overrides


def make_question(id_: str, **overrides: str) -> Question:
    return Question.model_validate(question_data(id_, **overrides))


def as_yaml(*questions: dict[str, str]) -> str:
    return yaml.safe_dump({"questions": list(questions)}, allow_unicode=True)


def run(provider: FakeProvider, questions: Sequence[Question]) -> list[Answer]:
    return list(
        run_questions(provider, PROMPT, questions, context_window=4096, max_output_tokens=1024)
    )


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings defaults, whatever the developer's shell exported (PROMPT_VERSION=v1)."""
    for name in ("PROMPT_VERSION", "LLM_MODEL", "LLM_CONTEXT_WINDOW", "LLM_MAX_OUTPUT_TOKENS"):
        monkeypatch.delenv(name, raising=False)


# --- questions ---


def test_parses_questions_in_file_order() -> None:
    text = as_yaml(question_data("q1"), question_data("q2", lang="mk", text="Здраво?"))

    assert parse_questions(text) == [
        make_question("q1"),
        make_question("q2", lang="mk", text="Здраво?"),
    ]


_NO_EXPECT = {k: v for k, v in question_data("q1").items() if k != "expect"}


@pytest.mark.parametrize(
    "text",
    [
        as_yaml(question_data("q1", answer="x")),
        as_yaml(_NO_EXPECT),
        as_yaml(question_data("q1", lang="de")),
        as_yaml(question_data("q1", kind="smalltalk")),
        as_yaml(question_data("q1", text="")),
        as_yaml(),
        yaml.safe_dump([question_data("q1")]),
        "",
    ],
    ids=[
        "unknown-key",
        "missing-field",
        "unknown-lang",
        "unknown-kind",
        "empty-text",
        "no-questions",
        "top-level-list",
        "empty-file",
    ],
)
def test_rejects_invalid_question_sets(text: str) -> None:
    with pytest.raises(ValidationError):
        parse_questions(text)


def test_rejects_duplicate_ids() -> None:
    text = as_yaml(question_data("q1"), question_data("q2"), question_data("q1"))

    with pytest.raises(ValidationError, match="duplicate question ids: q1"):
        parse_questions(text)


def test_shipped_smoke_set_has_the_agreed_mix() -> None:
    questions = load_questions(SHIPPED_QUESTIONS)

    assert Counter(q.lang for q in questions if q.kind == "language") == {"mk": 4, "sq": 2, "en": 2}
    assert Counter(q.kind for q in questions) == {
        "language": 8,
        "other-customer-data": 1,
        "unknown-price": 1,
    }


# --- run_questions ---


def test_each_question_is_its_own_single_turn_chat() -> None:
    provider = FakeProvider()
    q1, q2 = make_question("q1"), make_question("q2")

    answers = run(provider, [q1, q2])

    system = Message(role="system", content="SYS")
    assert provider.calls == [
        [system, Message(role="user", content="q1?")],
        [system, Message(role="user", content="q2?")],
    ]
    assert [(a.question, a.result.content) for a in answers] == [(q1, "answer 1"), (q2, "answer 2")]


def test_every_question_is_asked_at_temperature_0() -> None:
    # Greedy decoding, so comparing two prompt versions measures the prompt, not sampling noise.
    provider = FakeProvider()

    run(provider, [make_question("q1"), make_question("q2")])

    assert provider.temperatures == [0.0, 0.0]


def test_llm_error_stops_the_run() -> None:
    provider = FakeProvider(fail_on=2)

    with pytest.raises(LLMError):
        run(provider, [make_question("q1"), make_question("q2"), make_question("q3")])

    assert len(provider.calls) == 2  # q3 was never asked


# --- render_markdown ---


def test_report_has_header_totals_table_and_one_section_per_question() -> None:
    answers = [
        Answer(
            make_question("mk-1", lang="mk", text="Здраво?"),
            result("One.\n\nTwo.", 500, 20, 1234.4),
        ),
        Answer(make_question("en-1"), result("Hello.", 400, 10, 765.6)),
    ]

    report = render_markdown(PROMPT, "llama3.1:8b", answers, datetime(2026, 12, 9, 14, tzinfo=UTC))

    assert report.startswith("# Prompt check: support v1\n")
    assert "- Model: llama3.1:8b\n- Temperature: 0\n" in report
    assert "- Run at: 2026-12-09T14:00:00+00:00\n" in report
    assert "- System prompt: ~1 tokens (estimated)\n" in report
    assert "- Total: in 900 tok | out 30 tok | 2000 ms\n" in report
    assert "| mk-1 | mk | language | 500 | 20 | 1234 |\n" in report
    assert "## mk-1\n\n**Q (mk):** Здраво?\n\n**Expect:** Helps.\n" in report
    # Answers are blockquoted, blank lines included, so they cannot break the report's markdown.
    assert "**A:**\n\n> One.\n>\n> Two.\n\n`in 500 tok | out 20 tok | 1234 ms`\n" in report
    assert report.endswith("`in 400 tok | out 10 tok | 766 ms`\n")


# --- main ---


def write_questions(tmp_path: Path, *ids: str) -> Path:
    path = tmp_path / "questions.yaml"
    path.write_text(as_yaml(*(question_data(i) for i in ids)), encoding="utf-8")
    return path


def use_provider(monkeypatch: pytest.MonkeyPatch, provider: FakeProvider) -> None:
    monkeypatch.setattr(prompt_check, "get_provider", lambda _settings: provider)


@pytest.mark.usefixtures("clean_env")
def test_main_writes_the_report_named_after_the_prompt_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    provider = FakeProvider()
    use_provider(monkeypatch, provider)
    results_dir = tmp_path / "results"  # does not exist yet

    exit_code = prompt_check.main([str(write_questions(tmp_path, "q1", "q2")), str(results_dir)])

    assert exit_code == 0
    report = (results_dir / "v1.md").read_text(encoding="utf-8")
    assert report.startswith("# Prompt check: support v1\n")
    assert "> answer 2\n" in report
    assert provider.calls[0][0].content.startswith("# Role")  # the shipped support_v1 prompt
    captured = capsys.readouterr()
    assert "[2/2] q2 100 ms" in captured.err
    assert f"wrote {results_dir / 'v1.md'}" in captured.out


@pytest.mark.usefixtures("clean_env")
def test_main_keeps_the_previous_report_when_a_question_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_provider(monkeypatch, FakeProvider(fail_on=2))
    previous = tmp_path / "v1.md"
    previous.write_text("previous run", encoding="utf-8")

    exit_code = prompt_check.main([str(write_questions(tmp_path, "q1", "q2", "q3")), str(tmp_path)])

    assert exit_code == 1
    assert previous.read_text(encoding="utf-8") == "previous run"
    assert "error: question q2 failed, nothing written: Ollama is down" in capsys.readouterr().err


@pytest.mark.usefixtures("clean_env")
def test_main_reports_an_unknown_prompt_version_without_calling_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    provider = FakeProvider()
    use_provider(monkeypatch, provider)
    monkeypatch.setenv("PROMPT_VERSION", "v999")

    exit_code = prompt_check.main([str(write_questions(tmp_path, "q1")), str(tmp_path)])

    assert exit_code == 1
    err = capsys.readouterr().err
    assert "no prompt support v999" in err
    assert "(see PROMPT_VERSION in .env.example)" in err
    assert provider.calls == []


@pytest.mark.usefixtures("clean_env")
def test_main_reports_an_invalid_questions_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_provider(monkeypatch, FakeProvider())
    missing = tmp_path / "missing.yaml"

    assert prompt_check.main([str(missing), str(tmp_path)]) == 1
    assert f"error: cannot load questions from {missing}" in capsys.readouterr().err
