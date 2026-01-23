import faiss
from service.embedding.embedding import EmbeddingModel, OpenAIEmbeddingModel
import numpy as np
from utils.logger import get_logger

logger = get_logger(__name__)


class RAG:
    def __init__(self, embedding_model: EmbeddingModel, index_path):
        self.embedding_model = embedding_model
        self.index_path = index_path
        self.index = None

    def load_index(self):
        if self.index is None:
            self.index = faiss.read_index(self.index_path)
        return self.index

    def save_index(self, save_path):
        faiss.write_index(self.index, save_path)

    def build_index(self, input_path, save_embeddings_path="embeddings.npy"):
        save_embedding_full_path = (
            "./embeddings/"
            + input_path.split("/")[-1].replace(".txt", "")
            + "/"
            + save_embeddings_path
        )
        logger.info(f"Save embedding path: {save_embedding_full_path}")
        logger.info("Building index...")
        embeddings = np.array([])

        try:
            embeddings = self.embedding_model.load_embeddings(save_embedding_full_path)
            logger.info("Embeddings loaded from file")
        except Exception as e:
            logger.warning(
                f"Failed to load embeddings from {save_embedding_full_path}: {str(e)}"
            )
            embeddings = np.array([])

        if embeddings.size == 0:
            embeddings = self.embed_text(input_path)
            try:
                self.embedding_model.save_embeddings(
                    embeddings, save_embedding_full_path
                )
                logger.info(f"Embeddings saved to {save_embedding_full_path}")
            except Exception as e:
                logger.error(
                    f"Failed to save embeddings to {save_embedding_full_path}: {str(e)}"
                )
        else:
            logger.info("Embeddings loaded from file")

        logger.debug(f"Embeddings shape: {embeddings.shape}")
        dim = embeddings[0].shape[0]
        self.index = faiss.IndexHNSWFlat(dim, 32)
        for embedding in embeddings:
            self.index.add(embedding.reshape(1, dim))

        logger.info(f"Index built successfully with {self.index.ntotal} vectors")

    def embed_text(self, input_path):
        return self.embedding_model.embed(input_path)

    def query(self, query_text, k=5):
        """
        Query the RAG system to retrieve relevant information.

        Args:
            query_text: The query string to search for
            k: Number of top results to return (default: 5)

        Returns:
            List of tuples containing (distance, index) for the top k results
        """
        # Load index if not already loaded
        if self.index is None:
            self.load_index()

        # Create embedding for the query
        query_embedding = self.embedding_model.create_embeddings(query_text)
        query_vector = np.array(query_embedding).reshape(1, -1)

        # Search the index
        distances, indices = self.index.search(query_vector, k)

        # Return results as a list of (distance, index) tuples
        results = []
        for i in range(len(indices[0])):
            results.append({
                "distance": float(distances[0][i]),
                "index": int(indices[0][i])
            })

        return results


if __name__ == "__main__":
    model = OpenAIEmbeddingModel()
    index = RAG(model, "./index.faiss")
    index.build_index("./docs/tiktok_7.txt")
    index.save_index("./index.faiss")
