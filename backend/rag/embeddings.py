from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def encode_documents(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    def encode_query(self, text):
        return self.model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
