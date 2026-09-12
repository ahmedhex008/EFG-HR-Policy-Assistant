"""Calibrate the dense-similarity refusal threshold on the small labeled set.

This is a development utility, not a production truth source. With only a few
negative questions, treat the selected threshold as a starting point and expand
the evaluation set before relying on it.
"""
import json
from pathlib import Path
from backend.rag.pipeline import RAGPipeline


def main():
    questions = json.loads(Path("evaluation/questions.json").read_text())
    rag = RAGPipeline()
    rows = []
    for item in questions:
        results = rag.retriever.retrieve(item["question"])
        sims = [r.get("similarity") for r in results if r.get("similarity") is not None]
        score = max(sims) if sims else 0.0
        rows.append((score, item["answerable"]))

    print("Observed best dense similarities:")
    for score, label in sorted(rows, reverse=True):
        print(f"  {score:.4f} -> {'answerable' if label else 'unanswerable'}")

    best = None
    for threshold_i in range(0, 91):
        threshold = threshold_i / 100
        tp = fp = fn = 0
        for score, answerable in rows:
            predicted_answerable = score >= threshold
            if predicted_answerable and answerable: tp += 1
            elif predicted_answerable and not answerable: fp += 1
            elif not predicted_answerable and answerable: fn += 1
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        candidate = (f1, threshold, precision, recall)
        if best is None or candidate > best:
            best = candidate

    f1, threshold, precision, recall = best
    print(f"\nSuggested threshold: {threshold:.2f}")
    print(f"Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f}")
    print("Use this only as a starting point; expand the benchmark before final submission.")

if __name__ == "__main__":
    main()
