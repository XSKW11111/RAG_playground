"""Integration tests for the RAG pipeline."""

import unittest
from unittest.mock import Mock, patch
import numpy as np
import tempfile
import os
import faiss

from rag import RAG
from service.embedding.embedding import OpenAIEmbeddingModel


class TestRAG(unittest.TestCase):
    """Test the RAG class."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_init(self, mock_config, mock_openai):
        """Test RAG initialization."""
        mock_config.OPENAI_API_KEY = "test-key"

        embedding_model = OpenAIEmbeddingModel()
        index_path = os.path.join(self.temp_dir, "test.faiss")

        rag = RAG(embedding_model, index_path)

        self.assertEqual(rag.embedding_model, embedding_model)
        self.assertEqual(rag.index_path, index_path)
        self.assertIsNone(rag.index)

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_load_index(self, mock_config, mock_openai):
        """Test loading a FAISS index."""
        mock_config.OPENAI_API_KEY = "test-key"

        # Create a simple FAISS index
        index_path = os.path.join(self.temp_dir, "test.faiss")
        dim = 128
        index = faiss.IndexFlatL2(dim)
        index.add(np.random.random((10, dim)).astype('float32'))
        faiss.write_index(index, index_path)

        embedding_model = OpenAIEmbeddingModel()
        rag = RAG(embedding_model, index_path)

        loaded_index = rag.load_index()

        self.assertIsNotNone(loaded_index)
        self.assertEqual(loaded_index.ntotal, 10)
        self.assertIs(rag.index, loaded_index)

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_load_index_cached(self, mock_config, mock_openai):
        """Test that load_index returns cached index."""
        mock_config.OPENAI_API_KEY = "test-key"

        # Create a simple FAISS index
        index_path = os.path.join(self.temp_dir, "test.faiss")
        dim = 128
        index = faiss.IndexFlatL2(dim)
        faiss.write_index(index, index_path)

        embedding_model = OpenAIEmbeddingModel()
        rag = RAG(embedding_model, index_path)

        first_load = rag.load_index()
        second_load = rag.load_index()

        self.assertIs(first_load, second_load)

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_save_index(self, mock_config, mock_openai):
        """Test saving a FAISS index."""
        mock_config.OPENAI_API_KEY = "test-key"

        embedding_model = OpenAIEmbeddingModel()
        index_path = os.path.join(self.temp_dir, "test.faiss")
        rag = RAG(embedding_model, index_path)

        # Create a simple index
        dim = 128
        rag.index = faiss.IndexFlatL2(dim)
        rag.index.add(np.random.random((10, dim)).astype('float32'))

        save_path = os.path.join(self.temp_dir, "saved.faiss")
        rag.save_index(save_path)

        self.assertTrue(os.path.exists(save_path))

        # Verify we can load it back
        loaded_index = faiss.read_index(save_path)
        self.assertEqual(loaded_index.ntotal, 10)

    @patch('rag.config')
    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_build_index(self, mock_embedding_config, mock_openai, mock_rag_config):
        """Test building an index from scratch with file loading and chunking in RAG."""
        from pathlib import Path
        
        mock_embedding_config.OPENAI_API_KEY = "test-key"
        mock_embedding_config.EMBEDDING_DIMENSIONS = 128
        
        mock_rag_config.CHUNK_SIZE = 10
        mock_rag_config.EMBEDDING_DIMENSIONS = 128
        mock_rag_config.EMBEDDINGS_DIR = Path(self.temp_dir)
        mock_rag_config.FAISS_HNSW_M = 32

        # Create temporary text file
        input_path = os.path.join(self.temp_dir, "test.txt")
        with open(input_path, 'w') as f:
            f.write("A" * 25)  # Will create 3 chunks (handled by RAG.embed_text())

        # Mock embeddings - should be called once per chunk
        mock_embedding = np.random.random(128).tolist()
        mock_response = Mock()
        mock_response.data = [Mock(embedding=mock_embedding)]

        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai.return_value = mock_client

        embedding_model = OpenAIEmbeddingModel()
        # Verify model has correct dimensions
        self.assertEqual(embedding_model.dimensions, 128)
        
        # Mock load_embeddings to raise FileNotFoundError so new embeddings are generated
        embedding_model.load_embeddings = Mock(side_effect=FileNotFoundError("File not found"))
        
        index_path = os.path.join(self.temp_dir, "test.faiss")
        rag = RAG(embedding_model, index_path)

        rag.build_index(input_path)

        self.assertIsNotNone(rag.index)
        self.assertEqual(rag.index.ntotal, 3)  # 3 chunks
        # Verify embed() was called 3 times (once per chunk) - RAG handles chunking
        self.assertEqual(mock_client.embeddings.create.call_count, 3)

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_query(self, mock_config, mock_openai):
        """Test querying the RAG system using embed() interface."""
        mock_config.OPENAI_API_KEY = "test-key"
        mock_config.EMBEDDING_DIMENSIONS = 128

        # Create a simple FAISS index
        index_path = os.path.join(self.temp_dir, "test.faiss")
        dim = 128
        index = faiss.IndexFlatL2(dim)
        # Add some random vectors
        vectors = np.random.random((10, dim)).astype('float32')
        index.add(vectors)
        faiss.write_index(index, index_path)

        # Mock query embedding - embed() should be called, not create_embeddings()
        query_embedding = np.random.random(dim).tolist()
        mock_response = Mock()
        mock_response.data = [Mock(embedding=query_embedding)]

        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai.return_value = mock_client

        embedding_model = OpenAIEmbeddingModel()
        rag = RAG(embedding_model, index_path)

        results = rag.query("test query", k=3)

        self.assertEqual(len(results), 3)
        for result in results:
            self.assertIn("distance", result)
            self.assertIn("index", result)
            self.assertIsInstance(result["distance"], float)
            self.assertIsInstance(result["index"], int)
        # Verify embed() was called (not create_embeddings())
        mock_client.embeddings.create.assert_called_once()
        call_args = mock_client.embeddings.create.call_args
        self.assertEqual(call_args.kwargs['input'], "test query")

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_query_loads_index_if_needed(self, mock_config, mock_openai):
        """Test that query loads index if not already loaded."""
        mock_config.OPENAI_API_KEY = "test-key"
        mock_config.EMBEDDING_DIMENSIONS = 128

        # Create a simple FAISS index
        index_path = os.path.join(self.temp_dir, "test.faiss")
        dim = 128
        index = faiss.IndexFlatL2(dim)
        vectors = np.random.random((10, dim)).astype('float32')
        index.add(vectors)
        faiss.write_index(index, index_path)

        # Mock query embedding
        query_embedding = np.random.random(dim).tolist()
        mock_response = Mock()
        mock_response.data = [Mock(embedding=query_embedding)]

        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai.return_value = mock_client

        embedding_model = OpenAIEmbeddingModel()
        rag = RAG(embedding_model, index_path)

        # Index should be None initially
        self.assertIsNone(rag.index)

        results = rag.query("test query", k=3)

        # Index should now be loaded
        self.assertIsNotNone(rag.index)
        self.assertEqual(len(results), 3)

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_query_different_k_values(self, mock_config, mock_openai):
        """Test querying with different k values."""
        mock_config.OPENAI_API_KEY = "test-key"
        mock_config.EMBEDDING_DIMENSIONS = 128

        # Create a FAISS index with 20 vectors
        index_path = os.path.join(self.temp_dir, "test.faiss")
        dim = 128
        index = faiss.IndexFlatL2(dim)
        vectors = np.random.random((20, dim)).astype('float32')
        index.add(vectors)
        faiss.write_index(index, index_path)

        # Mock query embedding
        query_embedding = np.random.random(dim).tolist()
        mock_response = Mock()
        mock_response.data = [Mock(embedding=query_embedding)]

        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai.return_value = mock_client

        embedding_model = OpenAIEmbeddingModel()
        rag = RAG(embedding_model, index_path)

        # Test with k=1
        results = rag.query("test query", k=1)
        self.assertEqual(len(results), 1)

        # Test with k=5
        results = rag.query("test query", k=5)
        self.assertEqual(len(results), 5)

        # Test with k=10
        results = rag.query("test query", k=10)
        self.assertEqual(len(results), 10)

    @patch('rag.config')
    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_embed_text(self, mock_embedding_config, mock_openai, mock_rag_config):
        """Test embed_text loads file, chunks text, and calls embed() for each chunk."""
        mock_embedding_config.OPENAI_API_KEY = "test-key"
        mock_embedding_config.EMBEDDING_DIMENSIONS = 128
        
        mock_rag_config.CHUNK_SIZE = 10
        mock_rag_config.EMBEDDING_DIMENSIONS = 128

        # Create temporary text file with content that will be chunked
        input_path = os.path.join(self.temp_dir, "test.txt")
        with open(input_path, 'w') as f:
            f.write("A" * 25)  # 25 chars, will create 3 chunks (10, 10, 5)

        # Mock embeddings - should be called once per chunk
        mock_embedding = np.random.random(128).tolist()
        mock_response = Mock()
        mock_response.data = [Mock(embedding=mock_embedding)]

        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai.return_value = mock_client

        embedding_model = OpenAIEmbeddingModel()
        # Verify model has correct dimensions
        self.assertEqual(embedding_model.dimensions, 128)
        
        index_path = os.path.join(self.temp_dir, "test.faiss")
        rag = RAG(embedding_model, index_path)

        embeddings = rag.embed_text(input_path)

        self.assertIsInstance(embeddings, np.ndarray)
        self.assertEqual(embeddings.shape[1], 128)
        self.assertEqual(embeddings.shape[0], 3)  # 3 chunks
        # Verify embed() was called 3 times (once per chunk)
        self.assertEqual(mock_client.embeddings.create.call_count, 3)
        # Verify each call used correct dimensions
        for call in mock_client.embeddings.create.call_args_list:
            self.assertEqual(call.kwargs['dimensions'], 128)


class TestRAGLearningResources(unittest.TestCase):
    """Test the RAG class learning resource functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_mock_article(self, url, title, content):
        """Helper to create a mock Article object."""
        from datetime import datetime
        from models.article import Article, ArticleMetadata
        return Article(
            url=url,
            metadata=ArticleMetadata(
                title=title,
                description=f"Description for {title}",
                headings=[title, "Section 1", "Section 2"]
            ),
            content=content,
            fetched_at=datetime.now()
        )

    def _create_mock_custom_document(self, content, parent_id=None, metadata=None):
        """Helper to create a mock CustomDocument with auto-generated UUID."""
        from models.document import CustomDocument
        return CustomDocument(
            document_id=None,  # Auto-generate UUID
            metadata=metadata or {"source": "http://test.com", "title": "Test"},
            chunks=[],
            raw_content=content,
            parent_document_id=parent_id
        )

    def _create_parent_with_chunks(self, source, title, chunk_contents):
        """Helper to create a parent document with chunks, handling UUID references."""
        from models.document import CustomDocument
        metadata = {"source": source, "title": title}

        parent = CustomDocument(
            document_id=None,
            metadata=metadata,
            chunks=[],
            raw_content=" ".join(chunk_contents),
            parent_document_id=None
        )

        chunks = []
        for content in chunk_contents:
            chunk = CustomDocument(
                document_id=None,
                metadata=metadata.copy(),
                chunks=[],
                raw_content=content,
                parent_document_id=parent.document_id
            )
            chunks.append(chunk)

        parent.set_chunks(chunks)
        return parent

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_init_learning_resource_variables(self, mock_config, mock_openai):
        """Test new instance variables are initialized correctly."""
        mock_config.OPENAI_API_KEY = "test-key"

        embedding_model = OpenAIEmbeddingModel()
        index_path = os.path.join(self.temp_dir, "test.faiss")
        rag = RAG(embedding_model, index_path)

        # Verify new learning resource variables
        self.assertEqual(rag.chunk_index_map, {})
        self.assertEqual(rag.chunks_store, {})
        self.assertEqual(rag.parent_store, {})
        self.assertIsNone(rag.learning_resource_manager)

    @patch('rag.LearningResourceManager')
    @patch('rag.config')
    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_build_learning_resource_index_success(
        self, mock_embed_config, mock_openai, mock_rag_config, mock_manager_class
    ):
        """Test successful learning resource index build."""
        from pathlib import Path
        from utils.fetch_models import BatchFetchResult
        from models.document import CustomDocument

        mock_embed_config.OPENAI_API_KEY = "test-key"
        mock_embed_config.EMBEDDING_DIMENSIONS = 128

        mock_rag_config.CHUNK_SIZE = 100
        mock_rag_config.EMBEDDING_DIMENSIONS = 128
        mock_rag_config.EMBEDDINGS_DIR = Path(self.temp_dir)
        mock_rag_config.FAISS_HNSW_M = 32

        # Create mock articles
        articles = [
            self._create_mock_article("http://test.com/1", "Article 1", "Content for article one. " * 10),
            self._create_mock_article("http://test.com/2", "Article 2", "Content for article two. " * 10),
        ]

        # Create mock documents with chunks (auto-generated UUIDs)
        parent1 = CustomDocument(
            document_id=None,  # Auto-generate UUID
            metadata={"source": "http://test.com/1", "title": "Article 1"},
            chunks=[],
            raw_content="Content for article one. " * 10,
            parent_document_id=None
        )
        chunk1 = CustomDocument(
            document_id=None,
            metadata={"source": "http://test.com/1", "title": "Article 1"},
            chunks=[],
            raw_content="Content for article one. Content",
            parent_document_id=parent1.document_id  # Reference actual parent UUID
        )
        chunk2 = CustomDocument(
            document_id=None,
            metadata={"source": "http://test.com/1", "title": "Article 1"},
            chunks=[],
            raw_content="for article one. Content for",
            parent_document_id=parent1.document_id
        )
        parent1.set_chunks([chunk1, chunk2])

        parent2 = CustomDocument(
            document_id=None,
            metadata={"source": "http://test.com/2", "title": "Article 2"},
            chunks=[],
            raw_content="Content for article two. " * 10,
            parent_document_id=None
        )
        chunk3 = CustomDocument(
            document_id=None,
            metadata={"source": "http://test.com/2", "title": "Article 2"},
            chunks=[],
            raw_content="Content for article two.",
            parent_document_id=parent2.document_id
        )
        parent2.set_chunks([chunk3])

        # Mock manager
        mock_manager = Mock()
        mock_manager.fetch_all.return_value = BatchFetchResult(
            items=articles,
            failures=[],
            total=2,
            success_count=2,
            failure_count=0
        )
        mock_manager.to_documents.return_value = [parent1, parent2]
        mock_manager_class.return_value = mock_manager

        # Mock embeddings
        mock_embedding = np.random.random(128).tolist()
        mock_response = Mock()
        mock_response.data = [Mock(embedding=mock_embedding)]
        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai.return_value = mock_client

        embedding_model = OpenAIEmbeddingModel()
        embedding_model.load_embeddings = Mock(side_effect=FileNotFoundError("No cache"))
        embedding_model.save_embeddings = Mock()

        index_path = os.path.join(self.temp_dir, "test.faiss")
        rag = RAG(embedding_model, index_path)

        result = rag.build_learning_resource_index(urls=["http://test.com/1", "http://test.com/2"])

        # Verify result structure
        self.assertEqual(result["total_documents"], 2)
        self.assertEqual(result["total_chunks"], 3)
        self.assertEqual(result["total_vectors"], 3)
        self.assertEqual(result["failures"], [])
        self.assertFalse(result["embeddings_cached"])

        # Verify index
        self.assertIsNotNone(rag.index)
        self.assertEqual(rag.index.ntotal, 3)

        # Verify stores populated
        self.assertEqual(len(rag.parent_store), 2)
        self.assertEqual(len(rag.chunks_store), 3)
        self.assertEqual(len(rag.chunk_index_map), 3)

        # Verify parent_store contains correct parents (by checking UUIDs)
        self.assertIn(parent1.document_id, rag.parent_store)
        self.assertIn(parent2.document_id, rag.parent_store)

        # Verify chunks have valid parent_document_id references
        for chunk_id, chunk in rag.chunks_store.items():
            self.assertIsNotNone(chunk.parent_document_id)
            self.assertIn(chunk.parent_document_id, rag.parent_store)

    @patch('rag.LearningResourceManager')
    @patch('rag.config')
    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_build_learning_resource_index_uses_cache(
        self, mock_embed_config, mock_openai, mock_rag_config, mock_manager_class
    ):
        """Test that embeddings are loaded from cache when available."""
        from pathlib import Path
        from utils.fetch_models import BatchFetchResult
        from models.document import CustomDocument

        mock_embed_config.OPENAI_API_KEY = "test-key"
        mock_embed_config.EMBEDDING_DIMENSIONS = 128

        mock_rag_config.CHUNK_SIZE = 100
        mock_rag_config.EMBEDDING_DIMENSIONS = 128
        mock_rag_config.EMBEDDINGS_DIR = Path(self.temp_dir)
        mock_rag_config.FAISS_HNSW_M = 32

        # Create mock document with 2 chunks
        parent = self._create_parent_with_chunks(
            "http://test.com/1", "Article 1",
            ["Test chunk 1", "Test chunk 2"]
        )

        # Mock manager
        mock_manager = Mock()
        mock_manager.fetch_all.return_value = BatchFetchResult(
            items=[self._create_mock_article("http://test.com/1", "Article 1", "Test")],
            failures=[],
            total=1,
            success_count=1,
            failure_count=0
        )
        mock_manager.to_documents.return_value = [parent]
        mock_manager_class.return_value = mock_manager

        # Mock cached embeddings (2 embeddings for 2 chunks)
        cached_embeddings = np.random.random((2, 128)).astype(np.float32)

        embedding_model = OpenAIEmbeddingModel()
        embedding_model.load_embeddings = Mock(return_value=cached_embeddings)
        embedding_model.save_embeddings = Mock()

        mock_client = Mock()
        mock_openai.return_value = mock_client

        index_path = os.path.join(self.temp_dir, "test.faiss")
        rag = RAG(embedding_model, index_path)

        result = rag.build_learning_resource_index(urls=["http://test.com/1"])

        # Verify cache was used
        self.assertTrue(result["embeddings_cached"])
        # Verify embed() was NOT called
        mock_client.embeddings.create.assert_not_called()
        # Verify save_embeddings was NOT called
        embedding_model.save_embeddings.assert_not_called()

    @patch('rag.LearningResourceManager')
    @patch('rag.config')
    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_build_learning_resource_index_cache_mismatch_regenerates(
        self, mock_embed_config, mock_openai, mock_rag_config, mock_manager_class
    ):
        """Test that cache size mismatch triggers regeneration."""
        from pathlib import Path
        from utils.fetch_models import BatchFetchResult

        mock_embed_config.OPENAI_API_KEY = "test-key"
        mock_embed_config.EMBEDDING_DIMENSIONS = 128

        mock_rag_config.CHUNK_SIZE = 100
        mock_rag_config.EMBEDDING_DIMENSIONS = 128
        mock_rag_config.EMBEDDINGS_DIR = Path(self.temp_dir)
        mock_rag_config.FAISS_HNSW_M = 32

        # Create mock document with 2 chunks
        parent = self._create_parent_with_chunks(
            "http://test.com/1", "Article 1",
            ["Test chunk 1", "Test chunk 2"]
        )

        # Mock manager
        mock_manager = Mock()
        mock_manager.fetch_all.return_value = BatchFetchResult(
            items=[self._create_mock_article("http://test.com/1", "Article 1", "Test")],
            failures=[],
            total=1,
            success_count=1,
            failure_count=0
        )
        mock_manager.to_documents.return_value = [parent]
        mock_manager_class.return_value = mock_manager

        # Mock cached embeddings with WRONG size (5 instead of 2)
        wrong_size_embeddings = np.random.random((5, 128)).astype(np.float32)

        mock_embedding = np.random.random(128).tolist()
        mock_response = Mock()
        mock_response.data = [Mock(embedding=mock_embedding)]
        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai.return_value = mock_client

        embedding_model = OpenAIEmbeddingModel()
        embedding_model.load_embeddings = Mock(return_value=wrong_size_embeddings)
        embedding_model.save_embeddings = Mock()

        index_path = os.path.join(self.temp_dir, "test.faiss")
        rag = RAG(embedding_model, index_path)

        result = rag.build_learning_resource_index(urls=["http://test.com/1"])

        # Verify cache was NOT used due to size mismatch
        self.assertFalse(result["embeddings_cached"])
        # Verify embed() WAS called (2 times for 2 chunks)
        self.assertEqual(mock_client.embeddings.create.call_count, 2)
        # Verify save_embeddings WAS called
        embedding_model.save_embeddings.assert_called_once()

    @patch('rag.LearningResourceManager')
    @patch('rag.config')
    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_build_learning_resource_index_partial_failures(
        self, mock_embed_config, mock_openai, mock_rag_config, mock_manager_class
    ):
        """Test pipeline continues with partial fetch failures."""
        from pathlib import Path
        from utils.fetch_models import BatchFetchResult, FetchError
        from models.document import CustomDocument

        mock_embed_config.OPENAI_API_KEY = "test-key"
        mock_embed_config.EMBEDDING_DIMENSIONS = 128

        mock_rag_config.CHUNK_SIZE = 100
        mock_rag_config.EMBEDDING_DIMENSIONS = 128
        mock_rag_config.EMBEDDINGS_DIR = Path(self.temp_dir)
        mock_rag_config.FAISS_HNSW_M = 32

        # Create mock document
        parent = self._create_parent_with_chunks(
            "http://test.com/1", "Article 1",
            ["Test chunk"]
        )

        # Mock failure
        fetch_error = FetchError(
            url="http://test.com/2",
            error_type="not_found",
            message="404 Not Found",
            status_code=404
        )

        # Mock manager with partial success
        mock_manager = Mock()
        mock_manager.fetch_all.return_value = BatchFetchResult(
            items=[self._create_mock_article("http://test.com/1", "Article 1", "Test")],
            failures=[fetch_error],
            total=2,
            success_count=1,
            failure_count=1
        )
        mock_manager.to_documents.return_value = [parent]
        mock_manager_class.return_value = mock_manager

        # Mock embeddings
        mock_embedding = np.random.random(128).tolist()
        mock_response = Mock()
        mock_response.data = [Mock(embedding=mock_embedding)]
        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai.return_value = mock_client

        embedding_model = OpenAIEmbeddingModel()
        embedding_model.load_embeddings = Mock(side_effect=FileNotFoundError("No cache"))
        embedding_model.save_embeddings = Mock()

        index_path = os.path.join(self.temp_dir, "test.faiss")
        rag = RAG(embedding_model, index_path)

        result = rag.build_learning_resource_index(urls=["http://test.com/1", "http://test.com/2"])

        # Pipeline should complete
        self.assertEqual(result["total_documents"], 1)
        self.assertEqual(result["total_chunks"], 1)
        # Failures should be reported
        self.assertEqual(len(result["failures"]), 1)
        self.assertEqual(result["failures"][0].url, "http://test.com/2")

    @patch('rag.LearningResourceManager')
    @patch('rag.config')
    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_build_learning_resource_index_all_failures_raises(
        self, mock_embed_config, mock_openai, mock_rag_config, mock_manager_class
    ):
        """Test ValueError raised when no articles fetched."""
        from pathlib import Path
        from utils.fetch_models import BatchFetchResult, FetchError

        mock_embed_config.OPENAI_API_KEY = "test-key"
        mock_rag_config.CHUNK_SIZE = 100
        mock_rag_config.EMBEDDINGS_DIR = Path(self.temp_dir)
        mock_rag_config.FAISS_HNSW_M = 32

        # Mock manager with all failures
        mock_manager = Mock()
        mock_manager.fetch_all.return_value = BatchFetchResult(
            items=[],
            failures=[
                FetchError(url="http://test.com/1", error_type="network", message="Connection failed", status_code=None),
                FetchError(url="http://test.com/2", error_type="not_found", message="404", status_code=404),
            ],
            total=2,
            success_count=0,
            failure_count=2
        )
        mock_manager_class.return_value = mock_manager

        embedding_model = OpenAIEmbeddingModel()
        index_path = os.path.join(self.temp_dir, "test.faiss")
        rag = RAG(embedding_model, index_path)

        with self.assertRaises(ValueError) as context:
            rag.build_learning_resource_index(urls=["http://test.com/1", "http://test.com/2"])

        self.assertIn("No articles could be fetched", str(context.exception))

    @patch('rag.LearningResourceManager')
    @patch('rag.config')
    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_build_learning_resource_index_progress_callback(
        self, mock_embed_config, mock_openai, mock_rag_config, mock_manager_class
    ):
        """Test progress callback is called for each stage."""
        from pathlib import Path
        from utils.fetch_models import BatchFetchResult
        from models.document import CustomDocument

        mock_embed_config.OPENAI_API_KEY = "test-key"
        mock_embed_config.EMBEDDING_DIMENSIONS = 128

        mock_rag_config.CHUNK_SIZE = 100
        mock_rag_config.EMBEDDING_DIMENSIONS = 128
        mock_rag_config.EMBEDDINGS_DIR = Path(self.temp_dir)
        mock_rag_config.FAISS_HNSW_M = 32

        # Create mock document with 1 chunk
        parent = self._create_parent_with_chunks(
            "http://test.com/1", "Article 1",
            ["Test chunk"]
        )

        # Mock manager
        mock_manager = Mock()
        mock_manager.fetch_all.return_value = BatchFetchResult(
            items=[self._create_mock_article("http://test.com/1", "Article 1", "Test")],
            failures=[],
            total=1,
            success_count=1,
            failure_count=0
        )
        mock_manager.to_documents.return_value = [parent]
        mock_manager_class.return_value = mock_manager

        # Mock embeddings
        mock_embedding = np.random.random(128).tolist()
        mock_response = Mock()
        mock_response.data = [Mock(embedding=mock_embedding)]
        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai.return_value = mock_client

        embedding_model = OpenAIEmbeddingModel()
        embedding_model.load_embeddings = Mock(side_effect=FileNotFoundError("No cache"))
        embedding_model.save_embeddings = Mock()

        index_path = os.path.join(self.temp_dir, "test.faiss")
        rag = RAG(embedding_model, index_path)

        # Track callback calls
        callback_calls = []
        def progress_callback(stage, current, total):
            callback_calls.append((stage, current, total))

        rag.build_learning_resource_index(
            urls=["http://test.com/1"],
            progress_callback=progress_callback
        )

        # Verify stages were reported
        stages_called = [call[0] for call in callback_calls]
        self.assertIn("fetch", stages_called)
        self.assertIn("convert", stages_called)
        self.assertIn("embed", stages_called)
        self.assertIn("index", stages_called)
        self.assertIn("complete", stages_called)

    @patch('rag.LearningResourceManager')
    @patch('rag.config')
    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_query_learning_resources_success(
        self, mock_embed_config, mock_openai, mock_rag_config, mock_manager_class
    ):
        """Test querying returns enriched results."""
        from pathlib import Path
        from utils.fetch_models import BatchFetchResult
        from models.document import CustomDocument

        mock_embed_config.OPENAI_API_KEY = "test-key"
        mock_embed_config.EMBEDDING_DIMENSIONS = 128

        mock_rag_config.CHUNK_SIZE = 100
        mock_rag_config.EMBEDDING_DIMENSIONS = 128
        mock_rag_config.EMBEDDINGS_DIR = Path(self.temp_dir)
        mock_rag_config.FAISS_HNSW_M = 32

        # Create mock document
        parent = self._create_parent_with_chunks(
            "http://test.com/article", "Test Article",
            ["This is the chunk content for testing"]
        )
        # Get the chunk for later verification
        test_chunk = parent.chunks[0]

        # Mock manager
        mock_manager = Mock()
        mock_manager.fetch_all.return_value = BatchFetchResult(
            items=[self._create_mock_article("http://test.com/article", "Test Article", "Content")],
            failures=[],
            total=1,
            success_count=1,
            failure_count=0
        )
        mock_manager.to_documents.return_value = [parent]
        mock_manager_class.return_value = mock_manager

        # Mock embeddings
        mock_embedding = np.random.random(128).tolist()
        mock_response = Mock()
        mock_response.data = [Mock(embedding=mock_embedding)]
        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai.return_value = mock_client

        embedding_model = OpenAIEmbeddingModel()
        embedding_model.load_embeddings = Mock(side_effect=FileNotFoundError("No cache"))
        embedding_model.save_embeddings = Mock()

        index_path = os.path.join(self.temp_dir, "test.faiss")
        rag = RAG(embedding_model, index_path)

        # Build index first
        rag.build_learning_resource_index(urls=["http://test.com/article"])

        # Query
        results = rag.query_learning_resources("test query", k=1)

        # Verify enriched results
        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertIn("distance", result)
        self.assertIn("chunk_id", result)
        self.assertIn("chunk_content", result)
        self.assertIn("parent_id", result)
        self.assertIn("title", result)
        self.assertIn("source", result)

        # Verify content
        self.assertEqual(result["chunk_id"], test_chunk.document_id)
        self.assertEqual(result["chunk_content"], "This is the chunk content for testing")
        self.assertEqual(result["parent_id"], parent.document_id)
        self.assertEqual(result["title"], "Test Article")
        self.assertEqual(result["source"], "http://test.com/article")

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_query_learning_resources_without_index_raises(self, mock_config, mock_openai):
        """Test ValueError raised when index not built."""
        mock_config.OPENAI_API_KEY = "test-key"

        embedding_model = OpenAIEmbeddingModel()
        index_path = os.path.join(self.temp_dir, "test.faiss")
        rag = RAG(embedding_model, index_path)

        # Don't build index - chunk_index_map should be empty
        with self.assertRaises(ValueError) as context:
            rag.query_learning_resources("test query")

        self.assertIn("No chunk index mapping found", str(context.exception))
        self.assertIn("build_learning_resource_index", str(context.exception))

    @patch('rag.LearningResourceManager')
    @patch('rag.config')
    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_build_learning_resource_index_fetches_sitemap(
        self, mock_embed_config, mock_openai, mock_rag_config, mock_manager_class
    ):
        """Test sitemap is fetched when urls=None."""
        from pathlib import Path
        from utils.fetch_models import BatchFetchResult
        from models.article import PageUrl

        mock_embed_config.OPENAI_API_KEY = "test-key"
        mock_embed_config.EMBEDDING_DIMENSIONS = 128

        mock_rag_config.CHUNK_SIZE = 100
        mock_rag_config.EMBEDDING_DIMENSIONS = 128
        mock_rag_config.EMBEDDINGS_DIR = Path(self.temp_dir)
        mock_rag_config.FAISS_HNSW_M = 32

        # Create mock document
        parent = self._create_parent_with_chunks(
            "http://test.com/1", "Article 1",
            ["Test chunk"]
        )

        # Mock sitemap URLs
        sitemap_urls = [
            PageUrl(url="http://test.com/1", path="/1"),
            PageUrl(url="http://test.com/2", path="/2"),
        ]

        # Mock manager
        mock_manager = Mock()
        mock_manager.fetch_sitemap.return_value = sitemap_urls
        mock_manager.fetch_all.return_value = BatchFetchResult(
            items=[self._create_mock_article("http://test.com/1", "Article 1", "Test")],
            failures=[],
            total=2,
            success_count=1,
            failure_count=1
        )
        mock_manager.to_documents.return_value = [parent]
        mock_manager_class.return_value = mock_manager

        # Mock embeddings
        mock_embedding = np.random.random(128).tolist()
        mock_response = Mock()
        mock_response.data = [Mock(embedding=mock_embedding)]
        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai.return_value = mock_client

        embedding_model = OpenAIEmbeddingModel()
        embedding_model.load_embeddings = Mock(side_effect=FileNotFoundError("No cache"))
        embedding_model.save_embeddings = Mock()

        index_path = os.path.join(self.temp_dir, "test.faiss")
        rag = RAG(embedding_model, index_path)

        # Call WITHOUT urls parameter
        rag.build_learning_resource_index(urls=None)

        # Verify fetch_sitemap was called
        mock_manager.fetch_sitemap.assert_called_once()
        # Verify fetch_all received URLs from sitemap
        mock_manager.fetch_all.assert_called_once()
        call_args = mock_manager.fetch_all.call_args
        self.assertEqual(call_args.kwargs['urls'], ["http://test.com/1", "http://test.com/2"])

    @patch('rag.LearningResourceManager')
    @patch('rag.config')
    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_parent_document_retrieval(
        self, mock_embed_config, mock_openai, mock_rag_config, mock_manager_class
    ):
        """Test that parent documents can be retrieved from chunks."""
        from pathlib import Path
        from utils.fetch_models import BatchFetchResult
        from models.document import CustomDocument

        mock_embed_config.OPENAI_API_KEY = "test-key"
        mock_embed_config.EMBEDDING_DIMENSIONS = 128

        mock_rag_config.CHUNK_SIZE = 100
        mock_rag_config.EMBEDDING_DIMENSIONS = 128
        mock_rag_config.EMBEDDINGS_DIR = Path(self.temp_dir)
        mock_rag_config.FAISS_HNSW_M = 32

        # Create mock document
        parent = self._create_parent_with_chunks(
            "http://test.com/article", "Parent Title",
            ["Chunk content here"]
        )
        expected_chunk = parent.chunks[0]

        # Mock manager
        mock_manager = Mock()
        mock_manager.fetch_all.return_value = BatchFetchResult(
            items=[self._create_mock_article("http://test.com/article", "Parent Title", "Content")],
            failures=[],
            total=1,
            success_count=1,
            failure_count=0
        )
        mock_manager.to_documents.return_value = [parent]
        mock_manager_class.return_value = mock_manager

        # Mock embeddings
        mock_embedding = np.random.random(128).tolist()
        mock_response = Mock()
        mock_response.data = [Mock(embedding=mock_embedding)]
        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai.return_value = mock_client

        embedding_model = OpenAIEmbeddingModel()
        embedding_model.load_embeddings = Mock(side_effect=FileNotFoundError("No cache"))
        embedding_model.save_embeddings = Mock()

        index_path = os.path.join(self.temp_dir, "test.faiss")
        rag = RAG(embedding_model, index_path)

        # Build index
        rag.build_learning_resource_index(urls=["http://test.com/article"])

        # Get chunk from chunks_store
        chunk_id = list(rag.chunks_store.keys())[0]
        chunk = rag.chunks_store[chunk_id]

        # Verify chunk has parent_document_id
        self.assertIsNotNone(chunk.parent_document_id)
        self.assertEqual(chunk.parent_document_id, parent.document_id)

        # Retrieve parent from parent_store
        retrieved_parent = rag.parent_store.get(chunk.parent_document_id)

        # Verify parent exists and has expected properties
        self.assertIsNotNone(retrieved_parent)
        self.assertEqual(retrieved_parent.document_id, chunk.parent_document_id)
        self.assertIn(chunk, retrieved_parent.chunks)
        self.assertEqual(retrieved_parent.metadata.get("source"), "http://test.com/article")
        self.assertEqual(retrieved_parent.metadata.get("title"), "Parent Title")


if __name__ == '__main__':
    unittest.main()
