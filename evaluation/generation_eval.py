"""Evaluate generated answers against the labelled generation benchmark.

The evaluator is deliberately deterministic and dependency-free. It uses the
gold facts in ``questions.json`` for correctness, retrieved text for
faithfulness, question/gold-answer overlap for relevance, and the policy's
canonical refusal for refusal correctness.
"""
import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable

from backend.rag.pipeline import RAGPipeline


REFUSAL = "I couldn't find this information in the provided HR policies."
STOPWORDS = {
    "a", "an", "and", "are", "be", "by", "can", "do", "does", "for", "from",
    "how", "if", "in", "is", "it", "may", "of", "on", "or", "the", "to",
    "what", "when", "which", "who", "with", "you",
}


def tokens(text: str) -> set[str]:
    """Return normalized content words, retaining numbers and decimals."""
    return {
        token
        for token in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
        if token not in STOPWORDS
    }


def fact_match(answer: str, fact: str) -> bool:
    """Allow small wording changes while requiring most of each gold fact."""
    answer_tokens = tokens(answer)
    fact_tokens = tokens(fact)
    if not fact_tokens:
        return True
    if fact.lower() in answer.lower():
        return True
    return len(answer_tokens & fact_tokens) / len(fact_tokens) >= 0.75


def correctness_score(answer: str, item: dict[str, Any]) -> float:
    facts = item.get("expected_facts", [])
    if not item["answerable"]:
        return 1.0 if REFUSAL.lower() in answer.lower() else 0.0
    if not facts:
        raise ValueError(f"{item['id']} has no expected_facts")
    return sum(fact_match(answer, fact) for fact in facts) / len(facts)


def faithfulness_score(answer: str, context: str, answerable: bool) -> float:
    """Measure the fraction of answer sentences supported by retrieved text."""
    if not answerable:
        return 1.0 if REFUSAL.lower() in answer.lower() else 0.0

    answer_body = re.split(r"\n\s*Sources\s*:?", answer, maxsplit=1, flags=re.I)[0]
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", answer_body)
        if sentence.strip()
    ]
    if not sentences:
        return 0.0

    context_tokens = tokens(context)
    supported = 0
    for sentence in sentences:
        sentence_tokens = tokens(sentence)
        if not sentence_tokens:
            continue
        overlap = len(sentence_tokens & context_tokens) / len(sentence_tokens)
        if overlap >= 0.35:
            supported += 1
    return supported / len(sentences)


def relevance_score(answer: str, question: str, reference: str, answerable: bool) -> float:
    """Score whether the response addresses the question rather than wandering."""
    if not answer.strip():
        return 0.0
    if not answerable:
        return 1.0 if REFUSAL.lower() in answer.lower() else 0.0

    answer_tokens = tokens(answer)
    reference_tokens = tokens(reference)
    if not answer_tokens or not reference_tokens:
        return 0.0
    reference_recall = len(answer_tokens & reference_tokens) / len(reference_tokens)
    question_tokens = tokens(question)
    question_overlap = (
        len(answer_tokens & question_tokens) / len(question_tokens)
        if question_tokens
        else 0.0
    )
    return min(1.0, (reference_recall + question_overlap) / 2)


def refusal_correct(answer: str, answerable: bool) -> float:
    refused = REFUSAL.lower() in answer.lower()
    return float(refused == (not answerable))


def evaluate_item(item: dict[str, Any], answer: str, retrieved: Iterable[dict[str, Any]]) -> dict[str, Any]:
    retrieved = list(retrieved)
    context = "\n\n".join(row.get("text", "") for row in retrieved)
    scores = {
        "correctness": correctness_score(answer, item),
        "faithfulness": faithfulness_score(answer, context, item["answerable"]),
        "relevance": relevance_score(
            answer, item["question"], item.get("reference_answer", ""), item["answerable"]
        ),
        "refusal_correctness": refusal_correct(answer, item["answerable"]),
    }
    return {
        "id": item["id"],
        "question": item["question"],
        "answer": answer,
        "scores": scores,
        "overall": sum(scores.values()) / len(scores),
        "retrieved_documents": sorted(
            {row["metadata"]["document_id"] for row in retrieved}
        ),
    }


def run(questions_path: Path) -> dict[str, Any]:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    rag = RAGPipeline()
    rows = []
    for item in questions:
        retrieved = rag.retriever.retrieve(item["question"])
        result = rag.ask(item["question"])
        rows.append(evaluate_item(item, result["answer"], retrieved))

    metric_names = (
        "correctness",
        "faithfulness",
        "relevance",
        "refusal_correctness",
    )
    averages = {
        name: sum(row["scores"][name] for row in rows) / len(rows)
        for name in metric_names
    }
    averages["overall"] = sum(averages.values()) / len(averages)
    return {"metrics": averages, "items": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG generation quality.")
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("evaluation/questions.json"),
        help="Path to the labelled generation benchmark.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for a JSON report.",
    )
    args = parser.parse_args()

    report = run(args.questions)
    print("Generation evaluation")
    for name, score in report["metrics"].items():
        print(f"{name.replace('_', ' ').title()}: {score:.3f}")
    print("\nPer-question results:")
    for row in report["items"]:
        scores = ", ".join(
            f"{name}={score:.2f}" for name, score in row["scores"].items()
        )
        print(f"- {row['id']}: {scores}")

    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nWrote report to {args.output}")


if __name__ == "__main__":
    main()
