"""Unit tests for the embedding module."""

import unittest
from unittest.mock import Mock, patch
import numpy as np
import tempfile
import os

from service.embedding.embedding import EmbeddingModel, OpenAIEmbeddingModel


class TestEmbeddingModel(unittest.TestCase):
    """Test the base EmbeddingModel class."""

    def test_embed_not_implemented(self):
        """Test that embed raises NotImplementedError."""
        model = EmbeddingModel()
        with self.assertRaises(NotImplementedError):
            model.embed("test")

    def test_query_not_implemented(self):
        """Test that query raises NotImplementedError."""
        model = EmbeddingModel()
        with self.assertRaises(NotImplementedError):
            model.query("test")


class TestOpenAIEmbeddingModel(unittest.TestCase):
    """Test the OpenAIEmbeddingModel class."""

    def setUp(self):
        """Set up test fixtures."""
        self.api_key = "test-api-key"
        self.model_name = "text-embedding-3-small"

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_init(self, mock_config, mock_openai):
        """Test model initialization."""
        mock_config.OPENAI_API_KEY = self.api_key

        model = OpenAIEmbeddingModel(self.model_name)

        self.assertEqual(model.model_name, self.model_name)
        mock_openai.assert_called_once_with(api_key=self.api_key)

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_init_default_model(self, mock_config, mock_openai):
        """Test model initialization with default model name."""
        mock_config.OPENAI_API_KEY = self.api_key

        model = OpenAIEmbeddingModel()

        self.assertEqual(model.model_name, "text-embedding-3-small")

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_init_with_dimensions(self, mock_config, mock_openai):
        """Test model initialization with dimensions parameter."""
        mock_config.OPENAI_API_KEY = self.api_key
        mock_config.EMBEDDING_DIMENSIONS = 768

        model = OpenAIEmbeddingModel(dimensions=1536)

        self.assertEqual(model.dimensions, 1536)
        mock_openai.assert_called_once_with(api_key=self.api_key)

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_init_default_dimensions(self, mock_config, mock_openai):
        """Test model initialization with default dimensions from config."""
        mock_config.OPENAI_API_KEY = self.api_key
        mock_config.EMBEDDING_DIMENSIONS = 768

        model = OpenAIEmbeddingModel()

        self.assertEqual(model.dimensions, 768)



    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_save_embeddings(self, mock_config, mock_openai):
        """Test saving embeddings to file."""
        mock_config.OPENAI_API_KEY = self.api_key

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "test.npy")
            embeddings = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])

            model = OpenAIEmbeddingModel()
            model.save_embeddings(embeddings, save_path)

            self.assertTrue(os.path.exists(save_path))
            loaded = np.load(save_path)
            np.testing.assert_array_equal(loaded, embeddings)

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_save_embeddings_creates_directory(self, mock_config, mock_openai):
        """Test that save_embeddings creates parent directories."""
        mock_config.OPENAI_API_KEY = self.api_key

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "nested", "dir", "test.npy")
            embeddings = np.array([[0.1, 0.2, 0.3]])

            model = OpenAIEmbeddingModel()
            model.save_embeddings(embeddings, save_path)

            self.assertTrue(os.path.exists(save_path))

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_load_embeddings(self, mock_config, mock_openai):
        """Test loading embeddings from file."""
        mock_config.OPENAI_API_KEY = self.api_key

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "test.npy")
            embeddings = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
            np.save(save_path, embeddings)

            model = OpenAIEmbeddingModel()
            loaded = model.load_embeddings(save_path)

            np.testing.assert_array_equal(loaded, embeddings)

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_load_embeddings_file_not_found(self, mock_config, mock_openai):
        """Test loading embeddings from non-existent file."""
        mock_config.OPENAI_API_KEY = self.api_key

        model = OpenAIEmbeddingModel()

        with self.assertRaises(IOError):
            model.load_embeddings("/nonexistent/file.npy")

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_embed_accepts_text_string(self, mock_config, mock_openai):
        """Test embed() accepts text string and returns list[float]."""
        mock_config.OPENAI_API_KEY = self.api_key
        mock_config.EMBEDDING_DIMENSIONS = 768

        # Mock the API response
        mock_embedding = [0.1] * 768
        mock_response = Mock()
        mock_response.data = [Mock(embedding=mock_embedding)]

        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai.return_value = mock_client

        model = OpenAIEmbeddingModel()
        # Verify model has correct dimensions from config
        self.assertEqual(model.dimensions, 768)
        
        result = model.embed("test text")

        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 768)
        self.assertTrue(all(isinstance(x, float) for x in result))
        mock_client.embeddings.create.assert_called_once_with(
            input="test text",
            model=model.model_name,
            dimensions=768
        )

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_embed_rejects_non_string(self, mock_config, mock_openai):
        """Test embed() raises TypeError for non-string input."""
        mock_config.OPENAI_API_KEY = self.api_key

        model = OpenAIEmbeddingModel()

        with self.assertRaises(TypeError):
            model.embed(123)

        with self.assertRaises(TypeError):
            model.embed(None)

        with self.assertRaises(TypeError):
            model.embed(["list", "of", "strings"])

        with self.assertRaises(TypeError):
            model.embed({"dict": "value"})

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_embed_rejects_empty_string(self, mock_config, mock_openai):
        """Test embed() raises ValueError for empty string."""
        mock_config.OPENAI_API_KEY = self.api_key

        model = OpenAIEmbeddingModel()

        with self.assertRaises(ValueError):
            model.embed("")

        with self.assertRaises(ValueError):
            model.embed("   ")

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_embed_returns_list_of_floats(self, mock_config, mock_openai):
        """Test embed() returns list[float] with correct dimensions."""
        mock_config.OPENAI_API_KEY = self.api_key
        mock_config.EMBEDDING_DIMENSIONS = 1536

        # Mock the API response
        mock_embedding = [0.5] * 1536
        mock_response = Mock()
        mock_response.data = [Mock(embedding=mock_embedding)]

        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai.return_value = mock_client

        model = OpenAIEmbeddingModel(dimensions=1536)
        result = model.embed("sample text")

        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1536)
        self.assertTrue(all(isinstance(x, float) for x in result))
        self.assertTrue(all(isinstance(x, (int, float)) for x in result))  # floats are numbers

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_embed_no_file_operations(self, mock_config, mock_openai):
        """Test embed() does not perform file I/O operations."""
        mock_config.OPENAI_API_KEY = self.api_key
        mock_config.EMBEDDING_DIMENSIONS = 768

        # Mock the API response
        mock_embedding = [0.1] * 768
        mock_response = Mock()
        mock_response.data = [Mock(embedding=mock_embedding)]

        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai.return_value = mock_client

        # Create model first (before patching open, in case __init__ uses it)
        model = OpenAIEmbeddingModel()
        
        # Mock file operations to ensure they're not called during embed()
        with patch('builtins.open', side_effect=Exception("File operations should not be called")):
            result = model.embed("test text")

            # Should succeed without file operations
            self.assertIsInstance(result, list)
            self.assertEqual(len(result), 768)

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_embed_no_text_chunking(self, mock_config, mock_openai):
        """Test embed() does not perform text chunking/preprocessing."""
        mock_config.OPENAI_API_KEY = self.api_key
        mock_config.EMBEDDING_DIMENSIONS = 768
        mock_config.CHUNK_SIZE = 10

        # Mock the API response - should be called once with full text
        mock_embedding = [0.1] * 768
        mock_response = Mock()
        mock_response.data = [Mock(embedding=mock_embedding)]

        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai.return_value = mock_client

        model = OpenAIEmbeddingModel()
        long_text = "A" * 100  # Longer than CHUNK_SIZE but should be embedded as single text
        result = model.embed(long_text)

        # Should be called once with the full text (no chunking)
        self.assertEqual(mock_client.embeddings.create.call_count, 1)
        call_args = mock_client.embeddings.create.call_args
        self.assertEqual(call_args.kwargs['input'], long_text)
        self.assertEqual(call_args.kwargs['dimensions'], 768)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 768)


if __name__ == '__main__':
    unittest.main()
