from pathlib import Path
from typing import Callable

import faiss
import numpy as np

import config
from service.embedding.embedding import EmbeddingModel, OpenAIEmbeddingModel
from service.resource_manager.learning_resource_manager import LearningResourceManager
from models.document import CustomDocument
from utils.fetch_models import FetchError
from utils.errors import NetworkError
from utils.logger import get_logger

logger = get_logger(__name__)


class RAG:
    def __init__(self, embedding_model: EmbeddingModel, index_path):
        self.embedding_model = embedding_model
        self.index_path = index_path
        self.index = None

        # Learning resource support
        self.chunk_index_map: dict[int, str] = {}  # FAISS index -> chunk document_id
        self.chunks_store: dict[str, CustomDocument] = {}  # document_id -> chunk
        self.parent_store: dict[str, CustomDocument] = {}  # document_id -> parent
        self.learning_resource_manager: LearningResourceManager | None = None

    def load_index(self):
        if self.index is None:
            self.index = faiss.read_index(self.index_path)
        return self.index

    def save_index(self, save_path):
        faiss.write_index(self.index, save_path)

    def build_index(self, input_path, save_embeddings_path="embeddings.npy"):
        input_name = Path(input_path).stem
        save_embedding_full_path = config.EMBEDDINGS_DIR / input_name / save_embeddings_path
        logger.info(f"Save embedding path: {save_embedding_full_path}")
        logger.info("Building index...")
        embeddings = np.array([])

        try:
            embeddings = self.embedding_model.load_embeddings(str(save_embedding_full_path))
            logger.info("Embeddings loaded from file")
        except (FileNotFoundError, IOError) as e:
            logger.warning(
                f"Failed to load embeddings from {save_embedding_full_path}: {str(e)}"
            )
            embeddings = np.array([])

        if embeddings.size == 0:
            embeddings = self.embed_text(input_path)
            try:
                self.embedding_model.save_embeddings(
                    embeddings, str(save_embedding_full_path)
                )
                logger.info(f"Embeddings saved to {save_embedding_full_path}")
            except (IOError, OSError) as e:
                logger.error(
                    f"Failed to save embeddings to {save_embedding_full_path}: {str(e)}"
                )

        logger.debug(f"Embeddings shape: {embeddings.shape}")
        dim = embeddings[0].shape[0]
        self.index = faiss.IndexHNSWFlat(dim, config.FAISS_HNSW_M)
        for embedding in embeddings:
            self.index.add(embedding.reshape(1, dim))

        logger.info(f"Index built successfully with {self.index.ntotal} vectors")

    def embed_text(self, input_path):
        """
        Load text from file, chunk it, and create embeddings.

        Args:
            input_path: Path to text file.

        Returns:
            NumPy array of embedding vectors (one per chunk).
        """
        # Load file content
        with open(input_path, 'r', encoding='utf-8') as f:
            text = f.read()

        # Chunk text (moved from embedding service)
        chunks = []
        for i in range(0, len(text), config.CHUNK_SIZE):
            chunks.append(text[i:i + config.CHUNK_SIZE])

        # Create embeddings for each chunk
        embeddings = []
        for chunk in chunks:
            embedding = self.embedding_model.embed(chunk)
            embeddings.append(embedding)

        return np.array(embeddings)

    def build_learning_resource_index(
        self,
        urls: list[str] | None = None,
        save_embeddings_path: str = "learning_resource_embeddings.npy",
        chunk_size: int | None = None,
        chunk_overlap: int = 100,
        progress_callback: Callable[[str, int, int], None] | None = None,
    ) -> dict:
        """
        Build FAISS index from learning resources (Effect House documentation).

        This method orchestrates the complete pipeline:
        1. Fetch articles using LearningResourceManager
        2. Convert to chunked CustomDocuments
        3. Generate embeddings for each chunk
        4. Build FAISS index
        5. Store chunk metadata for retrieval

        Args:
            urls: URLs to fetch. If None, fetches sitemap first.
            save_embeddings_path: Cache filename for embeddings (stored under EMBEDDINGS_DIR/learning_resource/).
            chunk_size: Max characters per chunk (default: config.CHUNK_SIZE).
            chunk_overlap: Overlap between chunks (default: 100).
            progress_callback: Optional callback(stage, current, total) for progress updates.
                Stages: "fetch", "convert", "embed", "index", "complete"

        Returns:
            Dict with:
                - total_documents: Number of parent documents processed
                - total_chunks: Total chunks created
                - total_vectors: Vectors added to FAISS index
                - failures: List of FetchError for failed fetches
                - embeddings_cached: Whether embeddings were loaded from cache

        Raises:
            ValueError: If no articles could be fetched.
            NetworkError: If sitemap fetch fails (when urls is None).
        """
        chunk_size = chunk_size if chunk_size is not None else config.CHUNK_SIZE

        logger.info("Starting learning resource index build")

        # Initialize manager if needed
        if self.learning_resource_manager is None:
            self.learning_resource_manager = LearningResourceManager()

        # Stage 1: Fetch articles
        logger.info("Stage 1: Fetching articles")
        if progress_callback:
            progress_callback("fetch", 0, 1)

        if urls is None:
            logger.info("No URLs provided, fetching from sitemap")
            page_urls = self.learning_resource_manager.fetch_sitemap()
            urls = [pu.url for pu in page_urls]
            logger.info(f"Found {len(urls)} URLs in sitemap")

        batch_result = self.learning_resource_manager.fetch_all(urls=urls)

        if progress_callback:
            progress_callback("fetch", 1, 1)

        if not batch_result.items:
            raise ValueError(f"No articles could be fetched. Failures: {len(batch_result.failures)}")

        logger.info(f"Fetched {batch_result.success_count} articles, {batch_result.failure_count} failures")

        # Stage 2: Convert to documents with chunks
        logger.info("Stage 2: Converting articles to documents")
        if progress_callback:
            progress_callback("convert", 0, len(batch_result.items))

        documents = self.learning_resource_manager.to_documents(
            batch_result.items,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        if progress_callback:
            progress_callback("convert", len(batch_result.items), len(batch_result.items))

        # Collect all chunks and populate stores
        all_chunks: list[CustomDocument] = []
        self.parent_store.clear()
        self.chunks_store.clear()
        self.chunk_index_map.clear()

        for doc in documents:
            self.parent_store[doc.document_id] = doc
            for chunk in doc.chunks:
                all_chunks.append(chunk)
                self.chunks_store[chunk.document_id] = chunk

        logger.info(f"Created {len(documents)} documents with {len(all_chunks)} total chunks")

        # Stage 3: Generate embeddings (with caching)
        logger.info("Stage 3: Generating embeddings")
        embeddings_full_path = config.EMBEDDINGS_DIR / "learning_resource" / save_embeddings_path
        embeddings = np.array([])
        embeddings_cached = False

        try:
            embeddings = self.embedding_model.load_embeddings(str(embeddings_full_path))
            if len(embeddings) == len(all_chunks):
                embeddings_cached = True
                logger.info(f"Loaded {len(embeddings)} embeddings from cache: {embeddings_full_path}")
            else:
                logger.warning(
                    f"Cache size mismatch (cached: {len(embeddings)}, needed: {len(all_chunks)}), "
                    "regenerating embeddings"
                )
                embeddings = np.array([])
        except (FileNotFoundError, IOError) as e:
            logger.info(f"No cached embeddings found: {e}")

        if embeddings.size == 0:
            logger.info(f"Generating embeddings for {len(all_chunks)} chunks")
            embeddings_list = []
            for i, chunk in enumerate(all_chunks):
                if progress_callback:
                    progress_callback("embed", i + 1, len(all_chunks))
                embedding = self.embedding_model.embed(chunk.raw_content)
                embeddings_list.append(embedding)
                if (i + 1) % 50 == 0:
                    logger.debug(f"Embedded {i + 1}/{len(all_chunks)} chunks")
            # FAISS requires float32 dtype
            embeddings = np.array(embeddings_list, dtype=np.float32)

            # Save to cache
            try:
                self.embedding_model.save_embeddings(embeddings, str(embeddings_full_path))
                logger.info(f"Saved embeddings to cache: {embeddings_full_path}")
            except (IOError, OSError) as e:
                logger.warning(f"Failed to save embeddings to cache: {e}")

        # Stage 4: Build FAISS index
        logger.info("Stage 4: Building FAISS index")
        if progress_callback:
            progress_callback("index", 0, 1)

        dim = embeddings[0].shape[0]
        self.index = faiss.IndexHNSWFlat(dim, config.FAISS_HNSW_M)

        # Ensure float32 dtype for FAISS compatibility
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)

        for i, (embedding, chunk) in enumerate(zip(embeddings, all_chunks)):
            self.index.add(embedding.reshape(1, -1))
            self.chunk_index_map[i] = chunk.document_id

        if progress_callback:
            progress_callback("index", 1, 1)

        logger.info(f"Index built successfully with {self.index.ntotal} vectors")

        # Complete
        if progress_callback:
            progress_callback("complete", 1, 1)

        result = {
            "total_documents": len(documents),
            "total_chunks": len(all_chunks),
            "total_vectors": self.index.ntotal,
            "failures": batch_result.failures,
            "embeddings_cached": embeddings_cached,
        }

        logger.info(
            f"Learning resource index build complete: "
            f"{result['total_documents']} documents, "
            f"{result['total_chunks']} chunks, "
            f"{result['total_vectors']} vectors"
        )

        return result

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

        # Create embedding for the query using embed() method
        query_embedding = self.embedding_model.embed(query_text)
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

    def query_learning_resources(self, query_text: str, k: int = 5) -> list[dict]:
        """
        Query learning resources and return enriched results with chunk content and metadata.

        Args:
            query_text: The query string to search for.
            k: Number of top results to return (default: 5).

        Returns:
            List of dicts, each containing:
                - distance: float - similarity distance
                - chunk_id: str - chunk document ID
                - chunk_content: str - the chunk text content
                - parent_id: str - parent document ID
                - title: str - article title from metadata
                - source: str - source URL from metadata

        Raises:
            ValueError: If index was not built with build_learning_resource_index().
        """
        if not self.chunk_index_map:
            raise ValueError(
                "No chunk index mapping found. "
                "Build index with build_learning_resource_index() first."
            )

        base_results = self.query(query_text, k)

        enriched_results = []
        for result in base_results:
            idx = result["index"]
            chunk_id = self.chunk_index_map.get(idx)

            if chunk_id is None:
                logger.warning(f"No chunk mapping found for index {idx}")
                continue

            chunk = self.chunks_store.get(chunk_id)
            if chunk is None:
                logger.warning(f"No chunk found for id {chunk_id}")
                continue

            enriched_results.append({
                "distance": result["distance"],
                "chunk_id": chunk_id,
                "chunk_content": chunk.raw_content,
                "parent_id": chunk.parent_document_id,
                "title": chunk.metadata.get("title", ""),
                "source": chunk.metadata.get("source", ""),
            })

        return enriched_results


if __name__ == "__main__":
    model = OpenAIEmbeddingModel()
    index = RAG(model, "./index.faiss")
    index.build_index("./docs/tiktok_7.txt")
    index.save_index("./index.faiss")
