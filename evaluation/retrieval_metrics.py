from pathlib import Path
from typing import Any


def _document_name(value: str) -> str:
    return Path(value.replace("\\", "/")).name.casefold()


def _matches(expected: dict[str, Any], retrieved: dict[str, Any]) -> bool:
    expected_name = _document_name(expected["document"])
    retrieved_name = _document_name(retrieved.get("source", ""))
    return (
        expected_name == retrieved_name
        and expected["page"] == retrieved.get("page")
    )


def score_retrieval(
    expected_sources: list[dict[str, Any]],
    retrieved_docs: list[dict[str, Any]],
    k: int,
) -> dict[str, float | int]:
    """Score whether any expected PDF/page is present in the top-k results."""
    if k < 1:
        raise ValueError("k must be at least 1")

    ranked_docs = retrieved_docs[:k]
    first_relevant_rank = next(
        (
            rank
            for rank, retrieved in enumerate(ranked_docs, start=1)
            if any(_matches(expected, retrieved) for expected in expected_sources)
        ),
        None,
    )
    return {
        f"hit_at_{k}": int(first_relevant_rank is not None),
        f"reciprocal_rank_at_{k}": (
            1 / first_relevant_rank if first_relevant_rank is not None else 0.0
        ),
    }


def summarize_retrieval(
    scores: list[dict[str, float | int]], k: int
) -> dict[str, float | int]:
    """Calculate mean Hit@k and MRR@k across evaluated questions."""
    if not scores:
        raise ValueError("Cannot summarize an empty evaluation")

    hit_key = f"hit_at_{k}"
    reciprocal_rank_key = f"reciprocal_rank_at_{k}"
    count = len(scores)
    return {
        "questions": count,
        hit_key: sum(score[hit_key] for score in scores) / count,
        f"mrr_at_{k}": sum(score[reciprocal_rank_key] for score in scores) / count,
    }