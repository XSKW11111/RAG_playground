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


if __name__ == '__main__':
    unittest.main()
