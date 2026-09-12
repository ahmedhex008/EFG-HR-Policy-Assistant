import json
from pathlib import Path
from backend.rag.pipeline import RAGPipeline


def reciprocal_rank(retrieved_ids, relevant_ids):
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def main():
    questions = json.loads(Path("evaluation/questions.json").read_text())
    rag = RAGPipeline()
    # Retrieval evaluation can use the existing local index; run `POST /ingest` first after data changes.
    recalls, precisions, mrrs = [], [], []
    for item in questions:
        results = rag.retriever.retrieve(item["question"])
        retrieved = [r["metadata"]["document_id"] for r in results]
        relevant = set(item["relevant_documents"])
        if not relevant:
            continue
        hits = sum(1 for doc in retrieved if doc in relevant)
        recalls.append(1.0 if hits > 0 else 0.0)
        precisions.append(hits / max(len(retrieved), 1))
        mrrs.append(reciprocal_rank(retrieved, relevant))

    print(f"Recall@{rag.retriever.final_top_k}: {sum(recalls)/len(recalls):.3f}")
    print(f"Precision@{rag.retriever.final_top_k}: {sum(precisions)/len(precisions):.3f}")
    print(f"MRR@{rag.retriever.final_top_k}: {sum(mrrs)/len(mrrs):.3f}")

if __name__ == "__main__":
    main()
