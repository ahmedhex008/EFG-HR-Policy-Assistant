import re
from rank_bm25 import BM25Okapi


def tokenize(text):
    return re.findall(r"[a-zA-Z0-9]+(?:[-'][a-zA-Z0-9]+)*", text.lower())

class BM25Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.tokenized = [tokenize(c.text) for c in chunks]
        self.index = BM25Okapi(self.tokenized)
        self.by_id = {c.chunk_id: c for c in chunks}

    def search(self, query, top_k):
        scores = self.index.get_scores(tokenize(query))
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        rows = []
        for idx, score in ranked:
            c = self.chunks[idx]
            rows.append({
                "chunk_id": c.chunk_id,
                "text": c.text,
                "metadata": {
                    "document_id": c.document_id,
                    "document_name": c.document_name,
                    "source_file": c.source_file,
                    "section": c.section,
                    "heading_path": " > ".join(c.heading_path),
                },
                "bm25_score": float(score),
            })
        return rows
