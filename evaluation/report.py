from typing import Any

from .retrieval_metrics import summarize_retrieval


def build_report(
    results: list[dict[str, Any]],
    k: int,
    judge_model: str,
    pass_threshold: float,
) -> dict[str, Any]:
    if not results:
        raise ValueError("Cannot build a report without evaluation results")
    if not 0 <= pass_threshold <= 1:
        raise ValueError("pass_threshold must be between 0 and 1")

    retrieval_summary = summarize_retrieval(
        [result["retrieval_metrics"] for result in results], k
    )
    reported_results = []
    for result in results:
        judge_scores = result["judge_scores"]
        failures = []
        if not result["retrieval_metrics"][f"hit_at_{k}"]:
            failures.append(f"retrieval_miss_at_{k}")
        if judge_scores["correctness_score"] < pass_threshold:
            failures.append("answer_correctness_below_threshold")
        if judge_scores["faithfulness_score"] < pass_threshold:
            failures.append("answer_faithfulness_below_threshold")
        reported_results.append(
            {
                **result,
                "evaluation": {
                    "passed": not failures,
                    "failure_reasons": failures,
                },
            }
        )

    count = len(results)
    passed = sum(not result["evaluation"]["failure_reasons"] for result in reported_results)
    summary = {
        "questions": count,
        "retrieval": retrieval_summary,
        "mean_correctness_score": sum(
            result["judge_scores"]["correctness_score"] for result in results
        )
        / count,
        "mean_faithfulness_score": sum(
            result["judge_scores"]["faithfulness_score"] for result in results
        )
        / count,
        "pass_threshold": pass_threshold,
        "passed_questions": passed,
        "failed_questions": count - passed,
        "pass_rate": passed / count,
    }
    return {
        "k": k,
        "judge_model": judge_model,
        "summary": summary,
        "results": reported_results,
    }