"""The results of one model, and its Markdown report."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import get_args

from telekom_docs.model import Language

from telekom_ingestion.chunk.model import Chunk
from telekom_ingestion.evaluate.golden import GoldenItem, Script
from telekom_ingestion.evaluate.metrics import mrr, recall_at

K = 5


@dataclass(frozen=True)
class Result:
    item: GoldenItem
    rank: int  # of the first chunk of an expected document
    top_chunk: Chunk
    top_score: float


@dataclass(frozen=True)
class ModelRun:
    model: str
    query_format: str
    dimension: int
    seconds_per_chunk: float
    results: tuple[Result, ...]


@dataclass(frozen=True)
class Setup:
    """What was the same for every model of the run."""

    golden_name: str
    run_at: datetime
    max_tokens: int
    documents: int
    chunks: int


def render_report(run: ModelRun, setup: Setup) -> str:
    misses = [result for result in run.results if result.rank > K]
    lines = [
        f"# Embedding eval: {run.model}",
        "",
        f"- Run at: {setup.run_at.isoformat(timespec='seconds')}",
        f"- Questions: {len(run.results)} ({setup.golden_name})",
        f"- Query format: `{run.query_format.replace(chr(10), chr(92) + 'n')}`",
        f"- Searched: {setup.chunks} chunks of {setup.documents} public documents (every version)",
        f"- Chunking: recursive, at most {setup.max_tokens} tokens",
        f"- Vector dimension: {run.dimension}",
        f"- Embedding time: {run.seconds_per_chunk * 1000:.1f} ms per chunk, in batches, "
        "without loading the model",
        "",
        "## Metrics",
        "",
        f"Recall@{K}: questions with a chunk of an expected document in the top {K}. MRR: mean of "
        "1 / rank of the first such chunk, over the full ranking.",
        "",
        f"| Questions | Recall@{K} | MRR |",
        "|---|---:|---:|",
        *(f"| {name} | {_recall(results)} | {_mrr(results)} |" for name, results in _splits(run)),
        "",
        f"## Misses ({len(misses)})",
        "",
    ]
    if not misses:
        lines.append("None.")
    else:
        lines += [
            "| id | question | language / script | expected | ranked first (similarity) "
            "| rank of expected | note |",
            "|---|---|---|---|---|---:|---|",
            *map(_miss, misses),
        ]
    return "\n".join(lines) + "\n"


def render_comparison(runs: Sequence[ModelRun]) -> str:
    return "\n".join(
        [
            f"| Model | Recall@{K} | MRR | Dimension | ms per chunk |",
            "|---|---:|---:|---:|---:|",
            *(
                f"| {run.model} | {_recall(run.results)} | {_mrr(run.results)} "
                f"| {run.dimension} | {run.seconds_per_chunk * 1000:.1f} |"
                for run in runs
            ),
        ]
    )


def _splits(run: ModelRun) -> list[tuple[str, list[Result]]]:
    """All questions, then each language and each script that has any."""
    splits = [("All", list(run.results))]
    for language in get_args(Language):
        splits.append(
            (f"Language: {language}", [r for r in run.results if r.item.language == language])
        )
    for script in get_args(Script):
        splits.append((f"Script: {script}", [r for r in run.results if r.item.script == script]))
    return [(name, results) for name, results in splits if results]


def _recall(results: Sequence[Result]) -> str:
    hits = sum(result.rank <= K for result in results)
    return f"{hits}/{len(results)} ({recall_at(K, [result.rank for result in results]):.0%})"


def _mrr(results: Sequence[Result]) -> str:
    return f"{mrr([result.rank for result in results]):.2f}"


def _miss(result: Result) -> str:
    item, top = result.item, result.top_chunk
    return (
        f"| {item.id} | {_cell(item.question)} | {item.language} / {item.script} "
        f"| {', '.join(item.expected_doc_ids)} "
        f"| {top.doc_id} v{top.version} ({result.top_score:.2f}) "
        f"| {result.rank} | {_cell(item.note or '')} |"
    )


def _cell(text: str) -> str:
    """Text safe inside a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")
