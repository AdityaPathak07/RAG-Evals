import argparse
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .faithfulness import create_judge, judge_answer
from .report import build_report
from .retrieval_metrics import score_retrieval

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "eval_dataset.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "results.json"


def load_dataset(path: Path, pdf_directory: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as dataset_file:
        dataset = json.load(dataset_file)
    if not isinstance(dataset, list) or not dataset:
        raise ValueError("The evaluation dataset must be a non-empty JSON list")

    available_pdfs = {pdf.name.casefold() for pdf in pdf_directory.glob("*.pdf")}
    seen_ids: set[Any] = set()
    for index, item in enumerate(dataset):
        if not isinstance(item, dict):
            raise ValueError(f"Dataset entry {index} must be a JSON object")
        for field in ("id", "question", "expected_answer", "expected_sources"):
            if field not in item:
                raise ValueError(f"Dataset entry {index} is missing {field!r}")
        if item["id"] in seen_ids:
            raise ValueError(f"Duplicate dataset id: {item['id']!r}")
        seen_ids.add(item["id"])
        if not isinstance(item["question"], str) or not item["question"].strip():
            raise ValueError(f"Dataset entry {item['id']!r} has an empty question")
        if (
            not isinstance(item["expected_answer"], str)
            or not item["expected_answer"].strip()
        ):
            raise ValueError(f"Dataset entry {item['id']!r} has an empty expected answer")
        if not isinstance(item["expected_sources"], list) or not item["expected_sources"]:
            raise ValueError(
                f"Dataset entry {item['id']!r} needs at least one expected source"
            )
        for source in item["expected_sources"]:
            if not isinstance(source, dict):
                raise ValueError(
                    f"Dataset entry {item['id']!r} has an invalid expected source"
                )
            document = source.get("document")
            page = source.get("page")
            if not isinstance(document, str) or not document:
                raise ValueError(
                    f"Dataset entry {item['id']!r} has an invalid source filename"
                )
            if isinstance(page, bool) or not isinstance(page, int) or page < 0:
                raise ValueError(
                    f"Dataset entry {item['id']!r} has an invalid zero-based page"
                )
            if Path(document.replace("\\", "/")).name.casefold() not in available_pdfs:
                raise ValueError(
                    f"Expected PDF {document!r} for dataset entry {item['id']!r} "
                    f"was not found in {pdf_directory}"
                )
    return dataset


def _serialize_document(document: Any) -> dict[str, Any]:
    metadata = document.metadata
    source = metadata.get("source") or metadata.get("file_path") or ""
    page = metadata.get("page")
    try:
        page = int(page) if page is not None else None
    except (TypeError, ValueError):
        page = None
    return {
        "source": Path(str(source).replace("\\", "/")).name,
        "page": page,
    }


def run_evaluation(
    dataset_path: Path,
    output_path: Path,
    pdf_directory: Path,
    k: int = 5,
    limit: int | None = None,
    pass_threshold: float = 0.7,
) -> dict[str, Any]:
    if k < 1:
        raise ValueError("k must be at least 1")
    if not 0 <= pass_threshold <= 1:
        raise ValueError("pass_threshold must be between 0 and 1")
    dataset = load_dataset(dataset_path, pdf_directory)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        dataset = dataset[:limit]

    load_dotenv(PROJECT_ROOT / ".env")
    judge, judge_model = create_judge()
    from main import run_rag

    results = []
    for item in dataset:
        rag_result = run_rag(item["question"], k=k)
        retrieved_docs = [_serialize_document(doc) for doc in rag_result["docs"]]
        judge_scores = judge_answer(
            judge=judge,
            question=item["question"],
            expected_answer=item["expected_answer"],
            answer=rag_result["answer"],
            context=rag_result["context"],
        )
        results.append(
            {
                "id": item["id"],
                "question": item["question"],
                "expected_answer": item["expected_answer"],
                "expected_sources": item["expected_sources"],
                "answer": rag_result["answer"],
                "context": rag_result["context"],
                "retrieved_docs": retrieved_docs,
                "retrieval_metrics": score_retrieval(
                    item["expected_sources"], retrieved_docs, k
                ),
                "judge_scores": judge_scores,
            }
        )

    report = build_report(results, k, judge_model, pass_threshold)
    report["dataset"] = str(dataset_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(report, output_file, indent=2, ensure_ascii=False)
        output_file.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the RAG evaluation dataset and score retrieval."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pdf-dir", type=Path, default=PROJECT_ROOT / "PDF")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--pass-threshold", type=float, default=0.7)
    parser.add_argument(
        "--limit", type=int, help="Run only the first N dataset questions"
    )
    args = parser.parse_args()

    report = run_evaluation(
        dataset_path=args.dataset,
        output_path=args.output,
        pdf_directory=args.pdf_dir,
        k=args.k,
        limit=args.limit,
        pass_threshold=args.pass_threshold,
    )
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    print(f"Detailed results written to {args.output}")


if __name__ == "__main__":
    main()