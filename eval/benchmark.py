"""Offline relevance benchmark for lexical and semantic rankers."""

import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aftercredits.embedding_similarity import cosine_similarity
from aftercredits.model_runtime import (
    ModelUnavailableError,
    create_semantic_embedding,
    create_semantic_embeddings,
    score_cross_encoder,
)
from aftercredits.recommender import _stage_one, recommend_books
from evaluation_data import EVALUATION_DATA
from hard_evaluation_data import HARD_EVALUATION_DATA


ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = Path(__file__).with_name("results.json")


def _ranked_scores(movie, method):
    books = movie["books"]
    records = [
        {
            "title": book["title"],
            "author": "Unknown",
            "description": book["description"],
        }
        for book in books
    ]
    if method == "lexical":
        ranked = _stage_one(
            movie["movie"],
            movie["description"],
            records,
            "",
        )
        return {item["book"]["title"]: item["score"] for item in ranked}
    if method == "bi_encoder":
        query_embedding = create_semantic_embedding(movie["description"])
        book_embeddings = create_semantic_embeddings([
            book["description"] for book in books
        ])
        return {
            book["title"]: cosine_similarity(
                query_embedding,
                book_embedding,
            )
            for book, book_embedding in zip(books, book_embeddings)
        }
    if method == "hybrid_rerank":
        result = recommend_books(
            movie["movie"],
            movie["description"],
            records,
            top_k=len(records),
            ranking_mode="hybrid",
            candidate_pool_size=len(records),
        )
        if result["fallback_reason"]:
            raise ModelUnavailableError(result["fallback_reason"])
        return {book["title"]: book["score"] for book in result["recommendations"]}
    raise ValueError(f"Unknown benchmark method: {method}")


def _metrics(movie, scores, latency_ms):
    books = movie["books"]
    predicted_order = sorted(
        books,
        key=lambda book: scores.get(book["title"], float("-inf")),
        reverse=True,
    )
    correct = 0
    comparisons = 0
    for index, first in enumerate(books):
        for second in books[index + 1:]:
            predicted_first = (
                scores.get(first["title"], float("-inf"))
                > scores.get(second["title"], float("-inf"))
            )
            expected_first = first["expected"] < second["expected"]
            correct += predicted_first == expected_first
            comparisons += 1

    relevance = {
        book["title"]: max(book["expected"] for book in books)
        - book["expected"]
        + 1
        for book in books
    }

    def dcg(ranked):
        return sum(
            (2 ** relevance[book["title"]] - 1) / math.log2(rank + 1)
            for rank, book in enumerate(ranked[:3], start=1)
        )

    ideal_order = sorted(
        books,
        key=lambda book: relevance[book["title"]],
        reverse=True,
    )
    reciprocal_rank = 1.0 / (
        next(
            rank
            for rank, book in enumerate(predicted_order, start=1)
            if book["expected"] == min(item["expected"] for item in books)
        )
    )
    return {
        "pairwise_accuracy": correct / comparisons if comparisons else 0.0,
        "ndcg_at_3": dcg(predicted_order) / dcg(ideal_order) if dcg(ideal_order) else 0.0,
        "mrr": reciprocal_rank,
        "average_latency_ms_per_query": latency_ms,
    }


def evaluate_dataset(dataset):
    results = {}
    for method in ("lexical", "bi_encoder", "hybrid_rerank"):
        query_metrics = []
        errors = []
        for movie in dataset:
            started = time.perf_counter()
            try:
                scores = _ranked_scores(movie, method)
            except ModelUnavailableError as error:
                errors.append(str(error))
                break
            latency = (time.perf_counter() - started) * 1000
            query_metrics.append(_metrics(movie, scores, latency))
        if errors:
            results[method] = {
                "status": "unavailable",
                "error": errors[0],
                "pairwise_accuracy": None,
                "ndcg_at_3": None,
                "mrr": None,
                "average_latency_ms_per_query": None,
            }
        else:
            results[method] = {
                "status": "ok",
                **{
                    key: sum(item[key] for item in query_metrics) / len(query_metrics)
                    for key in query_metrics[0]
                },
                "queries": len(query_metrics),
            }
    return results


def _markdown_table(results):
    lines = [
        "| Dataset | Method | Pairwise Accuracy | NDCG@3 | MRR | Avg. latency (ms/query) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dataset_name, methods in results.items():
        for method, metrics in methods.items():
            if metrics["status"] != "ok":
                values = ["N/A", "N/A", "N/A", "N/A"]
            else:
                values = [
                    f"{metrics['pairwise_accuracy']:.3f}",
                    f"{metrics['ndcg_at_3']:.3f}",
                    f"{metrics['mrr']:.3f}",
                    f"{metrics['average_latency_ms_per_query']:.1f}",
                ]
            lines.append(
                f"| {dataset_name} | {method} | "
                + " | ".join(values)
                + " |"
            )
    return "\n".join(lines)


def main():
    results = {
        "standard": evaluate_dataset(EVALUATION_DATA),
        "hard": evaluate_dataset(HARD_EVALUATION_DATA),
    }
    RESULTS_PATH.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(_markdown_table(results))
    print(f"\nSaved machine-readable results to {RESULTS_PATH}.")


if __name__ == "__main__":
    main()
