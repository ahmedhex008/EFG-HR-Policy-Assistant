import chromadb
from chromadb.config import Settings
from pathlib import Path
from .models import Chunk

class VectorStore:
    def __init__(self, path: Path, collection_name: str):
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def rebuild(self, chunks, embeddings):
        # Rebuilding makes ingestion deterministic for this small assessment.
        try:
            self.client.delete_collection(self.collection.name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name,
            metadata={"hnsw:space": "cosine"},
        )
        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[{
                "document_id": c.document_id,
                "document_name": c.document_name,
                "source_file": c.source_file,
                "section": c.section,
                "heading_path": " > ".join(c.heading_path),
            } for c in chunks],
        )

    def search(self, query_embedding, top_k):
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        rows = []
        for doc, metadata, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            rows.append({
                "text": doc,
                "metadata": metadata,
                "distance": distance,
                "similarity": 1.0 - distance,
            })
        return rows
