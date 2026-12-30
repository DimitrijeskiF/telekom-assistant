"""Ranking and retrieval metrics. A ranking is a list of chunks, best first, and a rank starts at 1.
A chunk is a hit if it belongs to an expected document."""

from collections.abc import Collection, Sequence
from math import sqrt, sumprod
from statistics import fmean


def rank_by_cosine(
    query: Sequence[float], chunks: Sequence[Sequence[float]]
) -> list[tuple[int, float]]:
    """(index of the chunk, cosine similarity), best first. Equal scores keep the chunks' order, so
    a run is repeatable."""
    query_length = _length(query)
    scores = [sumprod(query, chunk) / (query_length * _length(chunk)) for chunk in chunks]
    return sorted(enumerate(scores), key=lambda pair: -pair[1])


def first_hit_rank(ranked_doc_ids: Sequence[str], expected: Collection[str]) -> int:
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in expected:
            return rank
    raise ValueError(f"not in the ranking: {', '.join(expected)}")


def recall_at(k: int, ranks: Sequence[int]) -> float:
    """Share of the questions whose first hit is in the top k."""
    return fmean(rank <= k for rank in ranks)


def mrr(ranks: Sequence[int]) -> float:
    """Mean reciprocal rank of the first hit, over the full ranking."""
    return fmean(1 / rank for rank in ranks)


def _length(vector: Sequence[float]) -> float:
    return sqrt(sumprod(vector, vector))
