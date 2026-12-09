"""`python -m ai_service.router.evaluate LABELED RESULTS_DIR` (make router-eval): route every
labeled message with the router prompt in ROUTER_PROMPT_VERSION, then print intent and language
accuracy, a confusion table and the failures, and write the same report to
RESULTS_DIR/<version>.md."""

import argparse
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ai_service.config import Settings, get_provider
from ai_service.llm.budget import ContextOverflowError
from ai_service.llm.provider import LLMError
from ai_service.prompts import Prompt, PromptError, load_prompt
from ai_service.router.router import Router
from ai_service.router.schema import INTENTS, Intent, Language, RouteDecision

PROMPT_NAME = "router"


class LabeledItem(BaseModel):
    # extra="forbid": a misspelt key in the YAML fails loudly instead of being ignored.
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    intent: Intent
    lang: Language
    note: str | None = None  # why the item is tricky, for the person reading failures


class _LabeledSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[LabeledItem] = Field(min_length=1)

    @field_validator("items")
    @classmethod
    def _ids_are_unique(cls, items: list[LabeledItem]) -> list[LabeledItem]:
        ids = [item.id for item in items]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate item ids: {', '.join(duplicates)}")
        return items


def parse_labeled(yaml_text: str) -> list[LabeledItem]:
    """Raises yaml.YAMLError or pydantic.ValidationError."""
    return _LabeledSet.model_validate(yaml.safe_load(yaml_text)).items


def load_labeled(path: Path) -> list[LabeledItem]:
    return parse_labeled(path.read_text(encoding="utf-8"))


class Prediction(NamedTuple):
    item: LabeledItem
    decision: RouteDecision

    @property
    def intent_ok(self) -> bool:
        return self.decision.intent == self.item.intent

    @property
    def lang_ok(self) -> bool:
        return self.decision.language == self.item.lang


def run_eval(router: Router, items: Sequence[LabeledItem]) -> Iterator[Prediction]:
    """Route each item on its own. Yields as each decision arrives; raises LLMError or
    ContextOverflowError on the first failure. A fallback is not a failure: it is an `unknown`."""
    for item in items:
        yield Prediction(item, router.route(item.text))


class Summary(NamedTuple):
    total: int
    intent_right: int
    lang_right: int
    # Mean self-reported confidence of the decisions whose intent was right / wrong (None: none).
    confidence_right: float | None
    confidence_wrong: float | None
    confusion: Counter[tuple[str, str]]  # (expected intent, predicted intent) -> count


def summarize(predictions: Sequence[Prediction]) -> Summary:
    right = [p.decision.confidence for p in predictions if p.intent_ok]
    wrong = [p.decision.confidence for p in predictions if not p.intent_ok]
    return Summary(
        total=len(predictions),
        intent_right=len(right),
        lang_right=sum(p.lang_ok for p in predictions),
        confidence_right=fmean(right) if right else None,
        confidence_wrong=fmean(wrong) if wrong else None,
        confusion=Counter((p.item.intent, p.decision.intent) for p in predictions),
    )


def _ratio(count: int, total: int) -> str:
    return f"{count}/{total} ({count / total:.0%})"


def _mean(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _cell(text: str) -> str:
    """Text safe inside a markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(
    prompt: Prompt, model: str, predictions: Sequence[Prediction], run_at: datetime
) -> str:
    summary = summarize(predictions)
    lines = [
        f"# Router eval: {prompt.name} {prompt.version}",
        "",
        f"- Model: {model}",
        "- Temperature: 0",
        f"- Run at: {run_at.isoformat(timespec='seconds')}",
        f"- Items: {summary.total}",
        "",
        "## Accuracy",
        "",
        f"- Intent: {_ratio(summary.intent_right, summary.total)}",
        f"- Language: {_ratio(summary.lang_right, summary.total)}",
        f"- Mean confidence: {_mean(summary.confidence_right)} when the intent is right,"
        f" {_mean(summary.confidence_wrong)} when it is wrong",
        "",
        "## Intent confusion",
        "",
        "Rows: expected intent. Columns: predicted intent.",
        "",
        f"| expected | {' | '.join(INTENTS)} |",
        f"|---|{'---:|' * len(INTENTS)}",
    ]
    for expected in INTENTS:
        counts = [summary.confusion[expected, predicted] for predicted in INTENTS]
        cells = " | ".join(str(count) if count else "·" for count in counts)
        lines.append(f"| {expected} | {cells} |")

    failures = [p for p in predictions if not (p.intent_ok and p.lang_ok)]
    lines += ["", f"## Failures ({len(failures)})", ""]
    if not failures:
        lines.append("None.")
    else:
        lines += [
            "| id | text | expected | got | confidence | note |",
            "|---|---|---|---|---:|---|",
        ]
        for p in failures:
            lines.append(
                f"| {p.item.id} | {_cell(p.item.text)} | {p.item.intent} / {p.item.lang}"
                f" | {p.decision.intent} / {p.decision.language}"
                f" | {p.decision.confidence:.2f} | {_cell(p.item.note or '')} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ai_service.router.evaluate",
        description="Route the labeled set with ROUTER_PROMPT_VERSION; write the report",
    )
    parser.add_argument("labeled", type=Path, help="labeled YAML file")
    parser.add_argument("results_dir", type=Path, help="directory to write <version>.md to")
    args = parser.parse_args(argv)

    try:
        settings = Settings()
    except ValidationError as exc:
        print(f"error: invalid configuration (see .env.example)\n{exc}", file=sys.stderr)
        return 1
    try:
        prompt = load_prompt(PROMPT_NAME, settings.router_prompt_version)
    except PromptError as exc:
        print(f"error: {exc} (see ROUTER_PROMPT_VERSION in .env.example)", file=sys.stderr)
        return 1
    try:
        items = load_labeled(args.labeled)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        print(f"error: cannot load labeled items from {args.labeled}\n{exc}", file=sys.stderr)
        return 1

    router = Router(get_provider(settings), prompt, context_window=settings.llm_context_window)
    predictions: list[Prediction] = []
    try:
        for p in run_eval(router, items):
            predictions.append(p)
            mark = "ok" if p.intent_ok and p.lang_ok else "MISS"
            print(
                f"[{len(predictions)}/{len(items)}] {p.item.id}:"
                f" {p.decision.intent} / {p.decision.language} {mark}",
                file=sys.stderr,
            )
    except (LLMError, ContextOverflowError) as exc:
        # Write nothing: a partial run must not overwrite the last complete results.
        failed = items[len(predictions)].id
        print(f"error: item {failed} failed, nothing written: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted, nothing written", file=sys.stderr)
        return 130

    report = render_markdown(prompt, settings.llm_model, predictions, datetime.now(UTC))
    path = args.results_dir / f"{prompt.version}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    print(report)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
