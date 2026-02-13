import argparse
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np

import config
from models.document import CustomDocument
from service.embedding.embedding import EmbeddingModel, OpenAIEmbeddingModel
from service.resource_manager.learning_resource_manager import LearningResourceManager
from utils.logger import get_logger

logger = get_logger(__name__)


class RAG:
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        index_path: str | Path,
        metadata_path: str | Path | None = None,
    ):
        self.embedding_model = embedding_model
        self.index_path = str(index_path)
        self.metadata_path = str(
            metadata_path or Path(self.index_path).with_suffix(".metadata.json")
        )
        self.index = None
        self.chunk_store: list[dict[str, Any]] = []

    def load_index(self):
        if self.index is None:
            self.index = faiss.read_index(self.index_path)
        return self.index

    def save_index(self, save_path):
        if self.index is None:
            raise ValueError("Index is not initialized. Build or load an index first.")
        faiss.write_index(self.index, save_path)

    def save_metadata(self, save_path: str | Path | None = None):
        if not self.chunk_store:
            raise ValueError("No chunk metadata available to save.")

        target_path = Path(save_path or self.metadata_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(self.chunk_store, f, ensure_ascii=True, indent=2)

        logger.info(f"Saved chunk metadata: {target_path}")

    def load_metadata(self, load_path: str | Path | None = None):
        target_path = Path(load_path or self.metadata_path)
        if not target_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {target_path}")

        with open(target_path, "r", encoding="utf-8") as f:
            records = json.load(f)

        if not isinstance(records, list):
            raise ValueError("Metadata file must contain a JSON list.")

        self.chunk_store = records
        logger.info(f"Loaded {len(self.chunk_store)} chunk records from {target_path}")
        return self.chunk_store

    def _build_faiss_index(self, embeddings: np.ndarray):
        if embeddings.size == 0:
            raise ValueError("Cannot build index from empty embeddings.")

        embeddings = embeddings.astype("float32")
        dim = embeddings.shape[1]
        self.index = faiss.IndexHNSWFlat(dim, config.FAISS_HNSW_M)
        self.index.add(embeddings)
        logger.info(f"Index built successfully with {self.index.ntotal} vectors")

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
        self._build_faiss_index(embeddings)

    def _chunk_text(self, text: str) -> list[str]:
        chunks = []
        for i in range(0, len(text), config.CHUNK_SIZE):
            chunks.append(text[i : i + config.CHUNK_SIZE])
        return chunks

    def embed_text(self, input_path):
        """
        Load text from file, chunk it, and create embeddings.

        Args:
            input_path: Path to text file.

        Returns:
            NumPy array of embedding vectors (one per chunk).
        """
        # Load file content
        with open(input_path, "r", encoding="utf-8") as f:
            text = f.read()

        chunks = self._chunk_text(text)

        # Create embeddings for each chunk
        embeddings = []
        for chunk in chunks:
            embedding = self.embedding_model.embed(chunk)
            embeddings.append(embedding)

        return np.array(embeddings)

    def _flatten_documents(self, documents: list[CustomDocument]) -> list[dict[str, Any]]:
        if not isinstance(documents, list):
            raise TypeError("documents must be a list of CustomDocument instances")

        flattened_chunks: list[dict[str, Any]] = []
        for document in documents:
            if not isinstance(document, CustomDocument):
                raise TypeError(
                    f"All documents must be CustomDocument instances, got {type(document)}"
                )

            chunks = document.chunks if document.chunks else [document]
            for chunk in chunks:
                if not chunk.raw_content or not chunk.raw_content.strip():
                    continue

                metadata = chunk.metadata.copy() if chunk.metadata else {}
                flattened_chunks.append(
                    {
                        "document_id": chunk.document_id,
                        "parent_document_id": chunk.parent_document_id
                        or document.document_id,
                        "source": metadata.get("source", ""),
                        "title": metadata.get("title", "Untitled"),
                        "content": chunk.raw_content,
                        "metadata": metadata,
                    }
                )

        if not flattened_chunks:
            raise ValueError("No non-empty chunks available for indexing.")

        return flattened_chunks

    def build_index_from_documents(
        self,
        documents: list[CustomDocument],
        dataset_name: str | None = None,
        save_embeddings_path: str = "embeddings.npy",
        save_metadata_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """
        Build an index from hierarchical CustomDocument objects.

        The index is built from each chunk's raw_content and stores metadata so query
        results can return source context.
        """
        flattened_chunks = self._flatten_documents(documents)
        chunk_texts = [chunk["content"] for chunk in flattened_chunks]

        resolved_dataset_name = dataset_name or getattr(
            config, "RAG_DATASET_NAME", "effecthouse_learn"
        )
        save_embedding_full_path = (
            config.EMBEDDINGS_DIR / resolved_dataset_name / save_embeddings_path
        )
        logger.info(f"Save embedding path: {save_embedding_full_path}")

        embeddings = np.array([])
        try:
            embeddings = self.embedding_model.load_embeddings(str(save_embedding_full_path))
            if len(embeddings) != len(chunk_texts):
                logger.warning(
                    "Cached embeddings size mismatch with chunk count. Regenerating embeddings."
                )
                embeddings = np.array([])
            else:
                logger.info("Embeddings loaded from file")
        except (FileNotFoundError, IOError) as e:
            logger.warning(
                f"Failed to load embeddings from {save_embedding_full_path}: {str(e)}"
            )

        if embeddings.size == 0:
            embedding_rows = []
            for idx, chunk_text in enumerate(chunk_texts, start=1):
                embedding_rows.append(self.embedding_model.embed(chunk_text))
                if idx % 100 == 0:
                    logger.info(f"Embedded {idx}/{len(chunk_texts)} chunks")
            embeddings = np.array(embedding_rows)
            self.embedding_model.save_embeddings(embeddings, str(save_embedding_full_path))
            logger.info(f"Embeddings saved to {save_embedding_full_path}")

        self._build_faiss_index(embeddings)
        self.chunk_store = flattened_chunks
        self.save_metadata(save_metadata_path)

        return {
            "document_count": len(documents),
            "chunk_count": len(flattened_chunks),
            "embedding_path": str(save_embedding_full_path),
            "metadata_path": str(save_metadata_path or self.metadata_path),
        }

    def _ensure_metadata_loaded(self):
        if self.chunk_store:
            return

        try:
            self.load_metadata()
        except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError):
            # Metadata is optional for backward compatibility with old indexes.
            self.chunk_store = []

    def query(self, query_text, k=5):
        """
        Query the RAG system to retrieve relevant information.

        Args:
            query_text: The query string to search for
            k: Number of top results to return (default: 5)

        Returns:
            List of dictionaries with distance/index, and chunk context when metadata exists.
        """
        # Load index if not already loaded
        if self.index is None:
            self.load_index()

        # Create embedding for the query using embed() method
        query_embedding = self.embedding_model.embed(query_text)
        query_vector = np.array(query_embedding).reshape(1, -1).astype("float32")

        # Search the index
        distances, indices = self.index.search(query_vector, k)
        self._ensure_metadata_loaded()

        # Return results as a list of dictionaries
        results = []
        for i in range(len(indices[0])):
            match_index = int(indices[0][i])
            result = {
                "distance": float(distances[0][i]),
                "index": match_index,
            }

            if 0 <= match_index < len(self.chunk_store):
                chunk = self.chunk_store[match_index]
                result.update(
                    {
                        "source": chunk.get("source"),
                        "title": chunk.get("title"),
                        "content": chunk.get("content"),
                        "metadata": chunk.get("metadata", {}),
                        "document_id": chunk.get("document_id"),
                        "parent_document_id": chunk.get("parent_document_id"),
                    }
                )

            results.append(result)

        return results


def build_effecthouse_learn_index(
    rag: RAG,
    sitemap_url: str | None = None,
    max_pages: int | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
):
    """
    End-to-end pipeline:
    1) Fetch Effect House sitemap
    2) Fetch all HTML pages
    3) Parse + chunk pages into CustomDocuments
    4) Build and persist FAISS index + metadata
    """
    manager = LearningResourceManager(
        sitemap_url=sitemap_url or config.EFFECTHOUSE_SITEMAP_URL,
        request_delay=config.FETCH_REQUEST_DELAY,
        timeout=config.FETCH_TIMEOUT,
        max_retries=config.FETCH_MAX_RETRIES,
    )
    page_urls = manager.fetch_sitemap()
    urls = [page.url for page in page_urls if page.path.startswith("/learn/")]

    if max_pages is not None and max_pages > 0:
        urls = urls[:max_pages]

    fetch_result = manager.fetch_all(urls=urls)
    if fetch_result.success_count == 0:
        raise RuntimeError("Failed to fetch any Effect House pages for indexing.")

    resolved_chunk_size = chunk_size if chunk_size is not None else config.CHUNK_SIZE
    resolved_chunk_overlap = (
        chunk_overlap if chunk_overlap is not None else config.CHUNK_OVERLAP
    )

    documents = manager.to_documents(
        fetch_result.items,
        chunk_size=resolved_chunk_size,
        chunk_overlap=resolved_chunk_overlap,
    )
    build_summary = rag.build_index_from_documents(
        documents,
        dataset_name=config.RAG_DATASET_NAME,
    )
    rag.save_index(rag.index_path)

    return {
        "sitemap_url_count": len(page_urls),
        "target_url_count": len(urls),
        "fetched_success_count": fetch_result.success_count,
        "fetched_failure_count": fetch_result.failure_count,
        **build_summary,
        "index_path": rag.index_path,
    }


def _parse_args():
    parser = argparse.ArgumentParser(description="Build/query the Effect House RAG index.")
    parser.add_argument(
        "--input-path",
        type=str,
        default=None,
        help="Legacy mode: build an index from a local text file.",
    )
    parser.add_argument(
        "--sitemap-url",
        type=str,
        default=config.EFFECTHOUSE_SITEMAP_URL,
        help="Effect House sitemap URL.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Optional cap for number of pages fetched from sitemap.",
    )
    parser.add_argument(
        "--index-path",
        type=str,
        default=str(config.INDEX_PATH),
        help="Path to output FAISS index.",
    )
    parser.add_argument(
        "--metadata-path",
        type=str,
        default=str(config.RAG_METADATA_PATH),
        help="Path to output chunk metadata JSON.",
    )
    parser.add_argument("--query", type=str, default=None, help="Run a query after build.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=config.DEFAULT_TOP_K,
        help="Number of nearest chunks to return for --query.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    model = OpenAIEmbeddingModel(
        model_name=config.OPENAI_MODEL, dimensions=config.EMBEDDING_DIMENSIONS
    )
    rag = RAG(model, args.index_path, metadata_path=args.metadata_path)

    if args.input_path:
        rag.build_index(args.input_path)
        rag.save_index(args.index_path)
        logger.info(f"Built index from local file: {args.input_path}")
    else:
        summary = build_effecthouse_learn_index(
            rag=rag,
            sitemap_url=args.sitemap_url,
            max_pages=args.max_pages,
        )
        logger.info(f"Effect House RAG pipeline complete: {summary}")

    if args.query:
        results = rag.query(args.query, k=args.top_k)
        print(json.dumps(results, indent=2))
