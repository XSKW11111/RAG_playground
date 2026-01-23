"""Unit tests for the embedding module."""

import unittest
from unittest.mock import Mock, patch, MagicMock
import numpy as np
from pathlib import Path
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
    def test_get_text_from_input_file(self, mock_config, mock_openai):
        """Test reading text from a file."""
        mock_config.OPENAI_API_KEY = self.api_key

        # Create a temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("Test content")
            temp_file = f.name

        try:
            model = OpenAIEmbeddingModel()
            text = model._get_text_from_input(temp_file)

            self.assertEqual(text, "Test content")
        finally:
            os.unlink(temp_file)

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_get_text_from_input_file_not_found(self, mock_config, mock_openai):
        """Test reading from a non-existent file."""
        mock_config.OPENAI_API_KEY = self.api_key

        model = OpenAIEmbeddingModel()

        with self.assertRaises(IOError):
            model._get_text_from_input("/nonexistent/file.txt")

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_process_text(self, mock_config, mock_openai):
        """Test text chunking."""
        mock_config.OPENAI_API_KEY = self.api_key
        mock_config.CHUNK_SIZE = 10

        model = OpenAIEmbeddingModel()
        text = "A" * 25  # 25 characters
        chunks = model.process_text(text)

        self.assertEqual(len(chunks), 3)  # 3 chunks (10, 10, 5)
        self.assertEqual(chunks[0], "A" * 10)
        self.assertEqual(chunks[1], "A" * 10)
        self.assertEqual(chunks[2], "A" * 5)

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_process_text_empty(self, mock_config, mock_openai):
        """Test processing empty text."""
        mock_config.OPENAI_API_KEY = self.api_key
        mock_config.CHUNK_SIZE = 10

        model = OpenAIEmbeddingModel()
        chunks = model.process_text("")

        # Empty text produces no chunks
        self.assertEqual(len(chunks), 0)

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_create_embeddings(self, mock_config, mock_openai):
        """Test creating embeddings via API."""
        mock_config.OPENAI_API_KEY = self.api_key

        # Mock the API response
        mock_embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
        mock_response = Mock()
        mock_response.data = [Mock(embedding=mock_embedding)]

        mock_client = Mock()
        mock_client.embeddings.create.return_value = mock_response
        mock_openai.return_value = mock_client

        model = OpenAIEmbeddingModel()
        result = model.create_embeddings("test text", dimensions=5)

        self.assertEqual(result, mock_embedding)
        mock_client.embeddings.create.assert_called_once_with(
            input="test text",
            model=model.model_name,
            dimensions=5
        )

    @patch('service.embedding.embedding.OpenAI')
    @patch('service.embedding.embedding.config')
    def test_create_embeddings_api_error(self, mock_config, mock_openai):
        """Test handling API errors when creating embeddings."""
        mock_config.OPENAI_API_KEY = self.api_key

        mock_client = Mock()
        mock_client.embeddings.create.side_effect = Exception("API Error")
        mock_openai.return_value = mock_client

        model = OpenAIEmbeddingModel()

        from openai import OpenAIError
        with self.assertRaises(OpenAIError):
            model.create_embeddings("test text")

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
    def test_embed_full_pipeline(self, mock_config, mock_openai):
        """Test the full embed pipeline with file input."""
        mock_config.OPENAI_API_KEY = self.api_key
        mock_config.CHUNK_SIZE = 10
        mock_config.EMBEDDING_DIMENSIONS = 3

        # Create temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("A" * 25)  # Will create 3 chunks
            temp_file = f.name

        try:
            # Mock API responses
            mock_embedding = [0.1, 0.2, 0.3]
            mock_response = Mock()
            mock_response.data = [Mock(embedding=mock_embedding)]

            mock_client = Mock()
            mock_client.embeddings.create.return_value = mock_response
            mock_openai.return_value = mock_client

            model = OpenAIEmbeddingModel()
            result = model.embed(temp_file)

            # Should have 3 embeddings (one per chunk)
            self.assertEqual(result.shape, (3, 3))
            # All embeddings should be the same (mocked)
            expected = np.array([mock_embedding] * 3)
            np.testing.assert_array_equal(result, expected)
        finally:
            os.unlink(temp_file)


if __name__ == '__main__':
    unittest.main()
