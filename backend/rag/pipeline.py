from pathlib import Path
from .loader import load_markdown_documents
from .chunker import build_chunks
from .embeddings import Embedder
from .vector_store import VectorStore
from .retriever import HybridRetriever
from .generator import Generator
from ..config import (
    DATA_DIR, CHROMA_DIR, EMBEDDING_MODEL, LLM_MODEL, GROQ_API_KEY,
    DENSE_TOP_K, BM25_TOP_K, FINAL_TOP_K, RRF_K, MIN_DENSE_SIMILARITY, COLLECTION_NAME
)

class RAGPipeline:
    def __init__(self):
        docs = load_markdown_documents(DATA_DIR)
        self.chunks = build_chunks(docs)
        self.embedder = Embedder(EMBEDDING_MODEL)
        self.store = VectorStore(CHROMA_DIR, COLLECTION_NAME)
        self.retriever = HybridRetriever(
            self.store, self.embedder, self.chunks,
            dense_top_k=DENSE_TOP_K,
            bm25_top_k=BM25_TOP_K,
            final_top_k=FINAL_TOP_K,
            rrf_k=RRF_K,
        )
        self.generator = Generator(GROQ_API_KEY, LLM_MODEL)

    def ingest(self):
        embeddings = self.embedder.encode_documents([c.text for c in self.chunks])
        self.store.rebuild(self.chunks, embeddings)
        return {"documents": 10, "chunks": len(self.chunks), "collection": COLLECTION_NAME}

    def ask(self, question):
        retrieved = self.retriever.retrieve(question)
        if not retrieved:
            return {
                "answer": "I couldn't find this information in the provided HR policies.",
                "sources": [], "retrieved_chunks": []
            }

        # Retrieval gate: use the strongest dense similarity available after fusion.
        dense_sims = [r.get("similarity") for r in retrieved if r.get("similarity") is not None]
        best_similarity = max(dense_sims) if dense_sims else 0.0
        if best_similarity < MIN_DENSE_SIMILARITY:
            return {
                "answer": "I couldn't find this information in the provided HR policies.",
                "sources": [],
                "retrieved_chunks": self._debug_rows(retrieved),
                "retrieval_status": "below_threshold",
                "best_dense_similarity": round(best_similarity, 4),
            }

        answer = self.generator.answer(question, retrieved)
        sources = []
        seen = set()
        for r in retrieved:
            m = r["metadata"]
            key = (m["document_id"], m["section"])
            if key not in seen:
                sources.append({
                    "document_id": m["document_id"],
                    "document": m["document_name"],
                    "section": m["section"],
                    "source_file": m["source_file"],
                })
                seen.add(key)
        return {
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": self._debug_rows(retrieved),
            "retrieval_status": "accepted",
            "best_dense_similarity": round(best_similarity, 4),
        }

    @staticmethod
    def _debug_rows(rows):
        return [{
            "document": r["metadata"]["document_name"],
            "document_id": r["metadata"]["document_id"],
            "section": r["metadata"]["section"],
            "rrf_score": round(r["rrf_score"], 6),
            "dense_similarity": None if r.get("similarity") is None else round(r["similarity"], 4),
        } for r in rows]
