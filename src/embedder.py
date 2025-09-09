from sentence_transformers import SentenceTransformer
import numpy as np
import os


class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: list) -> np.ndarray:
        if not texts:
            raise ValueError("The input text list is empty.")
        try:
            embeddings = self.model.encode(texts, convert_to_numpy=True)
            embeddings_dim = embeddings.shape[1]
            if embeddings_dim != 384:
                raise ValueError(f"Unexpected embedding dimension: {embeddings_dim}. Expected 384.")
            return embeddings, embeddings_dim
        except Exception as e:
            raise Exception(f"An error occurred during embedding: {e}")