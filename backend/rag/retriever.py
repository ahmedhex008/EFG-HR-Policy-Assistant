from .bm25 import BM25Retriever
from .models import Chunk

class HybridRetriever:
    def __init__(self, vector_store, embedder, chunks, dense_top_k=8, bm25_top_k=8, final_top_k=4, rrf_k=60):
        self.vector_store = vector_store
        self.embedder = embedder
        self.bm25 = BM25Retriever(chunks)
        self.dense_top_k = dense_top_k
        self.bm25_top_k = bm25_top_k
        self.final_top_k = final_top_k
        self.rrf_k = rrf_k

    def retrieve(self, query):
        dense = self.vector_store.search(self.embedder.encode_query(query), self.dense_top_k)
        sparse = self.bm25.search(query, self.bm25_top_k)

        fused = {}
        for rank, row in enumerate(dense, start=1):
            # Chroma metadata does not contain the chunk id in search response,
            # so we identify a chunk by document + section + source.
            key = self._key(row["metadata"])
            fused.setdefault(key, {**row, "rrf_score": 0.0})
            fused[key]["rrf_score"] += 1.0 / (self.rrf_k + rank)

        for rank, row in enumerate(sparse, start=1):
            key = self._key(row["metadata"])
            fused.setdefault(key, {**row, "rrf_score": 0.0})
            fused[key]["rrf_score"] += 1.0 / (self.rrf_k + rank)
            if "similarity" not in fused[key]:
                fused[key]["similarity"] = None

        results = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
        return results[: self.final_top_k]

    @staticmethod
    def _key(metadata):
        return (metadata.get("document_id"), metadata.get("source_file"), metadata.get("section"))
