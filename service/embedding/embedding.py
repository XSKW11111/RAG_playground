from openai import OpenAI, OpenAIError
import os
import numpy as np
from utils.logger import get_logger
import config

logger = get_logger(__name__)


class EmbeddingModel:
    def embed(self, input_data) -> list[float]:
        raise NotImplementedError("Embed method not implemented")

    def query(self, query) -> str:
        raise NotImplementedError("Query method not implemented")


class OpenAIEmbeddingModel(EmbeddingModel):
    def __init__(self, model_name="text-embedding-3-small", dimensions: int = None):
        """
        Initialize OpenAI Embedding Model.

        Args:
            model_name: The OpenAI embedding model to use (default: text-embedding-3-small)
            dimensions: Embedding dimensions (default: config.EMBEDDING_DIMENSIONS)

        Raises:
            ValueError: If dimensions is invalid or API key is missing
        """
        self.model_name = model_name
        self.dimensions = dimensions if dimensions is not None else config.EMBEDDING_DIMENSIONS
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)

    def embed(self, text: str) -> list[float]:
        """
        Embed text string into a vector representation.

        Args:
            text: Text string to embed. Must be non-empty string.

        Returns:
            List of floats representing the embedding vector.
            Length determined by instance dimensions.

        Raises:
            TypeError: If input is not a string.
            ValueError: If input is empty or whitespace-only.
            OpenAIError: If API call fails (network, authentication, rate limit, etc.).
        """
        # Input type validation
        if not isinstance(text, str):
            raise TypeError(
                f"embed() accepts only text strings, not {type(text).__name__}. "
                f"File paths are not supported. Load file content before calling embed()."
            )

        # Input content validation
        if not text.strip():
            raise ValueError("embed() requires non-empty text string")

        try:
            logger.debug(f"Creating embedding for text (length: {len(text)}, dimensions: {self.dimensions})")
            response = self.client.embeddings.create(
                input=text,
                model=self.model_name,
                dimensions=self.dimensions
            )
            embedding = response.data[0].embedding
            logger.debug(f"Successfully created embedding (dimensions: {len(embedding)})")
            return embedding
        except Exception as e:
            logger.error(f"Failed to create embedding: {str(e)}")
            raise OpenAIError(f"Failed to create embedding: {str(e)}") from e

    def save_embeddings(self, embeddings: np.ndarray, save_path: str):
        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            np.save(save_path, embeddings)
        except Exception as e:
            raise IOError(f"Failed to save embeddings to {save_path}: {str(e)}")

    def load_embeddings(self, load_path: str) -> np.ndarray:
        try:
            return np.load(load_path, allow_pickle=False)
        except Exception as e:
            raise IOError(f"Failed to load embeddings from {load_path}: {str(e)}")

