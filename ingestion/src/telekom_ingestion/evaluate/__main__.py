"""`python -m telekom_ingestion.evaluate GOLDEN MANIFEST RESULTS_DIR --models a,b` (make
embed-compare): search the public chunks with the questions of GOLDEN, in memory, and write one
report per embedding model."""

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import yaml

from telekom_ingestion.chunk.model import Chunk
from telekom_ingestion.chunk.strategies import chunk_document
from telekom_ingestion.config import ChunkSettings, OllamaSettings
from telekom_ingestion.embed.formats import QueryFormat, query_format
from telekom_ingestion.embed.ollama import OllamaEmbedder
from telekom_ingestion.embed.provider import EmbeddingError, EmbeddingProvider
from telekom_ingestion.evaluate.golden import GoldenItem, check_doc_ids, parse_golden
from telekom_ingestion.evaluate.metrics import first_hit_rank, rank_by_cosine
from telekom_ingestion.evaluate.report import (
    ModelRun,
    Result,
    Setup,
    render_comparison,
    render_report,
)
from telekom_ingestion.parse.corpus import ParseError, parse_corpus


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate embedding models on our questions")
    parser.add_argument("golden", type=Path, help="YAML file with the questions")
    parser.add_argument("manifest", type=Path, help="manifest of the knowledge base")
    parser.add_argument("results_dir", type=Path, help="directory for the reports")
    parser.add_argument("--models", required=True, type=_models, help="Ollama names: a,b")
    args = parser.parse_args(argv)
    try:
        reports = _evaluate(args.golden, args.manifest, args.models)
    # ValueError: the question file, the manifest, the settings, a model without a query format
    except (EmbeddingError, ParseError, OSError, ValueError, yaml.YAMLError) as exc:
        # Nothing is written before every model is done: a failed run keeps the last results.
        print(f"error, nothing written: {exc}", file=sys.stderr)
        return 1
    args.results_dir.mkdir(parents=True, exist_ok=True)
    for name, report in reports.items():
        path = args.results_dir / name
        path.write_text(report, encoding="utf-8")
        print(f"wrote {path}")
    return 0


def _models(value: str) -> list[str]:
    models = list(dict.fromkeys(name.strip() for name in value.split(",") if name.strip()))
    if not models:
        raise argparse.ArgumentTypeError("no model given")
    return models


def _evaluate(golden: Path, manifest: Path, models: Sequence[str]) -> dict[str, str]:
    """File name -> report. Prints the comparison of the models."""
    items = parse_golden(golden.read_text(encoding="utf-8"))
    documents = parse_corpus(manifest).documents
    check_doc_ids(items, [doc.meta for doc in documents])
    formats = {model: query_format(model) for model in models}  # before any slow call

    settings = ChunkSettings()
    public = [doc for doc in documents if doc.meta.audience == "public"]
    # One fixed strategy: two runs then differ only in the model.
    chunks = [chunk for doc in public for chunk in chunk_document(doc, "recursive", settings)]
    setup = Setup(golden.name, datetime.now(UTC), settings.max_tokens, len(public), len(chunks))

    runs = []
    for model in models:
        print(f"{model}: {len(items)} questions, {len(chunks)} chunks ...", file=sys.stderr)
        runs.append(run_model(model, formats[model], get_embedder(model), items, chunks))
    print(render_comparison(runs))
    return {
        f"{golden.stem}-{run.model.replace(':', '-').replace('/', '-')}.md": render_report(
            run, setup
        )
        for run in runs
    }


def get_embedder(model: str) -> EmbeddingProvider:
    return OllamaEmbedder(OllamaSettings().ollama_base_url, model)


def run_model(
    model: str,
    query: QueryFormat,
    embedder: EmbeddingProvider,
    items: Sequence[GoldenItem],
    chunks: Sequence[Chunk],
) -> ModelRun:
    # The questions first: this call loads the model, so the time of the chunks does not include it.
    question_vectors = embedder.embed([query.apply(item.question) for item in items])
    start = perf_counter()
    chunk_vectors = embedder.embed([chunk.text for chunk in chunks])
    seconds = perf_counter() - start

    results = []
    for item, vector in zip(items, question_vectors, strict=True):
        ranking = rank_by_cosine(vector, chunk_vectors)
        top_index, top_score = ranking[0]
        rank = first_hit_rank([chunks[i].doc_id for i, _ in ranking], item.expected_doc_ids)
        results.append(Result(item, rank, chunks[top_index], top_score))
    return ModelRun(
        model=model,
        query_format=query.query,
        dimension=len(chunk_vectors[0]),
        seconds_per_chunk=seconds / len(chunks),
        results=tuple(results),
    )


if __name__ == "__main__":
    sys.exit(main())
