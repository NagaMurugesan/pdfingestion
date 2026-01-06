from sentence_transformers import SentenceTransformer
import torch
import logging

logger = logging.getLogger(__name__)

class EmbeddingGenerator:
    _model_instance = None
    _model_name = None

    @classmethod
    def get_model(cls, model_name, device='cpu'):
        """
        Singleton pattern to load model only once per executor/worker process.
        """
        if cls._model_instance is None or cls._model_name != model_name:
            logger.info(f"Loading embedding model: {model_name} on {device}")
            cls._model_instance = SentenceTransformer(model_name, device=device)
            cls._model_name = model_name
        return cls._model_instance

    @staticmethod
    def generate_embeddings_batch(texts, model_name, batch_size=32, device='cpu'):
        """
        Generates embeddings for a batch of texts.
        """
        model = EmbeddingGenerator.get_model(model_name, device)
        # encode returns numpy array by default
        embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=False)
        return embeddings.tolist()
