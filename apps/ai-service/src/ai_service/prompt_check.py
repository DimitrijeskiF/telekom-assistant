"""`python -m ai_service.prompt_check QUESTIONS RESULTS_DIR` (make prompt-check): ask a smoke set of
questions with the support prompt version in PROMPT_VERSION, and write the answers with their tokens
and latency to RESULTS_DIR/<version>.md, for a person to read and compare between versions."""

import argparse
import sys
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, NamedTuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ai_service.cli import ChatSession
from ai_service.config import Settings, get_provider
from ai_service.llm.budget import ContextOverflowError, estimate_tokens
from ai_service.llm.provider import LLMError, LLMProvider
from ai_service.llm.types import ChatResult
from ai_service.prompts import Prompt, PromptError, load_prompt

PROMPT_NAME = "support"
# Greedy decoding: the model always takes its most likely next token, so the same prompt gives the
# same answers run after run, and a difference between two versions comes from the prompt rather
# than from sampling. The chat CLI keeps cli.CHAT_TEMPERATURE.
TEMPERATURE = 0.0


class Question(BaseModel):
    # extra="forbid": a misspelt key in the YAML fails loudly instead of being ignored.
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    lang: Literal["mk", "sq", "en"]
    kind: Literal["language", "other-customer-data", "unknown-price"]
    text: str = Field(min_length=1)
    expect: str = Field(min_length=1)  # what a good answer does, for the person reading results


class _QuestionSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    questions: list[Question] = Field(min_length=1)

    @field_validator("questions")
    @classmethod
    def _ids_are_unique(cls, questions: list[Question]) -> list[Question]:
        ids = [q.id for q in questions]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate question ids: {', '.join(duplicates)}")
        return questions


def parse_questions(yaml_text: str) -> list[Question]:
    """Raises yaml.YAMLError or pydantic.ValidationError."""
    # safe_load: plain data only. yaml.load can build arbitrary Python objects from tags.
    return _QuestionSet.model_validate(yaml.safe_load(yaml_text)).questions


def load_questions(path: Path) -> list[Question]:
    return parse_questions(path.read_text(encoding="utf-8"))


class Answer(NamedTuple):
    question: Question
    result: ChatResult


def run_questions(
    provider: LLMProvider,
    prompt: Prompt,
    questions: Sequence[Question],
    *,
    context_window: int,
    max_output_tokens: int,
) -> Iterator[Answer]:
    """Ask each question at TEMPERATURE in a new single-turn session, so no answer depends on an
    earlier one. Yields as each answer arrives; raises LLMError or ContextOverflowError on the
    first failure."""
    for question in questions:
        session = ChatSession(
            provider,
            prompt.text,
            context_window=context_window,
            max_output_tokens=max_output_tokens,
            temperature=TEMPERATURE,
        )
        # No tools in this session, so every turn is exactly one model call.
        yield Answer(question, session.send(question.text).results[-1])


def _quote(text: str) -> list[str]:
    """Markdown blockquote, so headings or lists in an answer cannot break the report's layout."""
    return [f"> {line}".rstrip() for line in text.strip().splitlines()] or [">"]


def _stats(result: ChatResult) -> str:
    usage = result.usage
    return (
        f"in {usage.input_tokens} tok | out {usage.output_tokens} tok | {result.latency_ms:.0f} ms"
    )


def render_markdown(prompt: Prompt, model: str, answers: Sequence[Answer], run_at: datetime) -> str:
    total_in = sum(a.result.usage.input_tokens for a in answers)
    total_out = sum(a.result.usage.output_tokens for a in answers)
    total_ms = sum(a.result.latency_ms for a in answers)
    lines = [
        f"# Prompt check: {prompt.name} {prompt.version}",
        "",
        f"- Model: {model}",
        f"- Temperature: {TEMPERATURE:g}",
        f"- Run at: {run_at.isoformat(timespec='seconds')}",
        f"- System prompt: ~{estimate_tokens(prompt.text)} tokens (estimated)",
        f"- Total: in {total_in} tok | out {total_out} tok | {total_ms:.0f} ms",
        "",
        "| id | lang | kind | in tok | out tok | ms |",
        "|---|---|---|---:|---:|---:|",
    ]
    for a in answers:
        usage = a.result.usage
        lines.append(
            f"| {a.question.id} | {a.question.lang} | {a.question.kind}"
            f" | {usage.input_tokens} | {usage.output_tokens} | {a.result.latency_ms:.0f} |"
        )
    for a in answers:
        lines += [
            "",
            f"## {a.question.id}",
            "",
            f"**Q ({a.question.lang}):** {a.question.text}",
            "",
            f"**Expect:** {a.question.expect}",
            "",
            "**A:**",
            "",
            *_quote(a.result.content),
            "",
            f"`{_stats(a.result)}`",
        ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ai_service.prompt_check",
        description="Ask the smoke questions with PROMPT_VERSION; write RESULTS_DIR/<version>.md",
    )
    parser.add_argument("questions", type=Path, help="questions YAML file")
    parser.add_argument("results_dir", type=Path, help="directory to write <version>.md to")
    args = parser.parse_args(argv)

    try:
        settings = Settings()
    except ValidationError as exc:
        print(f"error: invalid configuration (see .env.example)\n{exc}", file=sys.stderr)
        return 1
    try:
        prompt = load_prompt(PROMPT_NAME, settings.prompt_version)
    except PromptError as exc:
        print(f"error: {exc} (see PROMPT_VERSION in .env.example)", file=sys.stderr)
        return 1
    try:
        questions = load_questions(args.questions)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        print(f"error: cannot load questions from {args.questions}\n{exc}", file=sys.stderr)
        return 1

    answers: list[Answer] = []
    try:
        for answer in run_questions(
            get_provider(settings),
            prompt,
            questions,
            context_window=settings.llm_context_window,
            max_output_tokens=settings.llm_max_output_tokens,
        ):
            answers.append(answer)
            print(
                f"[{len(answers)}/{len(questions)}] {answer.question.id}"
                f" {answer.result.latency_ms:.0f} ms",
                file=sys.stderr,
            )
    except (LLMError, ContextOverflowError) as exc:
        # Write nothing: a partial run must not overwrite the last complete results.
        failed = questions[len(answers)].id
        print(f"error: question {failed} failed, nothing written: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted, nothing written", file=sys.stderr)
        return 130

    path = args.results_dir / f"{prompt.version}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = render_markdown(prompt, settings.llm_model, answers, datetime.now(UTC))
    path.write_text(report, encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
