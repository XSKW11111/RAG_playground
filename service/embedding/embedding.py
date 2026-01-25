from openai import OpenAI, OpenAIError
import os
from pathlib import Path
from typing import List
import numpy as np
from utils.logger import get_logger
import config

logger = get_logger(__name__)


class EmbeddingModel:
    def embed(self, input_data) -> np.ndarray:
        raise NotImplementedError("Embed method not implemented")

    def query(self, query) -> str:
        raise NotImplementedError("Query method not implemented")


class OpenAIEmbeddingModel(EmbeddingModel):
    def __init__(self, model_name="text-embedding-3-small"):
        """
        Initialize OpenAI Embedding Model.

        Args:
            model_name: The OpenAI embedding model to use (default: text-embedding-3-small)
        """

        self.model_name = model_name
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)

    def embed(self, input_data) -> np.ndarray:
        """
        Embed text or file content into a vector.

        Args:
            input_data: Either a string of text or a file path (.txt or .md)

        Returns:
            List of floats representing the embedding vector

        Raises:
            FileNotFoundError: If the file path doesn't exist
            ValueError: If the file format is not supported
            openai.OpenAIError: If the API call fails
        """
        # Determine if input is a file path or text string
        text = self._get_text_from_input(input_data)

        chunks = self.process_text(text)
        # Call OpenAI API to generate embeddings

        embeddings = np.array([]).reshape(0, config.EMBEDDING_DIMENSIONS)
        for i, chunk in enumerate(chunks):
            try:
                embedding = self.create_embeddings(chunk, config.EMBEDDING_DIMENSIONS)
                embedding = np.array(embedding)
                logger.debug(
                    f"Embedding {i + 1}/{len(chunks)} - shape: {embedding.shape}"
                )
                embeddings = np.concatenate(
                    (embeddings, embedding.reshape(1, config.EMBEDDING_DIMENSIONS)),
                    axis=0,
                )
            except Exception as e:
                logger.error(
                    f"Failed to generate embedding for chunk {i + 1}: {str(e)}"
                )
                raise OpenAIError(f"Failed to generate embedding: {str(e)}")
        return embeddings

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

    def _get_text_from_input(self, input_data) -> str:
        """
        Extract text from input, whether it's a string or file path.

        Args:
            input_data: Either a string or file path

        Returns:
            The text content as a string

        Raises:
            FileNotFoundError: If the file doesn't exist
            ValueError: If the file format is not supported
        """
        # Check if input_data is a file path
        path = Path(input_data)

        try:
            with open(path, "r") as f:
                return f.read()
        except Exception as e:
            raise IOError(f"Failed to read file {path}: {str(e)}")

    def process_text(self, text) -> List[str]:
        """
        Process text by splitting it into chunks of the specified size.
        """
        chunks = []
        for i in range(0, len(text), config.CHUNK_SIZE):
            chunks.append(text[i : i + config.CHUNK_SIZE])
        return chunks

    def create_embeddings(self, text, dimensions=768) -> List[float]:
        """
        Create embeddings for the given text.
        """
        try:
            response = self.client.embeddings.create(
                input=text, model=self.model_name, dimensions=dimensions
            )

            return response.data[0].embedding
        except Exception as e:
            raise OpenAIError(f"Failed to create embeddings: {str(e)}")
