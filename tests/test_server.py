"""Integration tests for the Flask API server."""

import unittest
from unittest.mock import Mock, patch, MagicMock
import json
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


class TestFlaskServer(unittest.TestCase):
    """Test the Flask API server."""

    def setUp(self):
        """Set up test fixtures."""
        # Create mock config with all required attributes
        self.mock_config = MagicMock()
        self.mock_config.OPENAI_API_KEY = "test-key"
        self.mock_config.MAX_QUERY_LENGTH = 2000
        self.mock_config.DEFAULT_TOP_K = 5
        self.mock_config.MAX_TOP_K = 20
        self.mock_config.FLASK_HOST = "127.0.0.1"
        self.mock_config.FLASK_PORT = 5000
        self.mock_config.FLASK_DEBUG = False
        self.mock_config.EMBEDDING_DIMENSIONS = 768
        self.mock_config.CHUNK_SIZE = 800
        self.mock_config.validate_config = Mock()

        # Create mock RAG instance
        self.mock_rag_instance = Mock()
        self.mock_rag_class = Mock(return_value=self.mock_rag_instance)

        # Create mock embedding model
        self.mock_embedding_class = Mock()

        # Apply patches before importing server
        self.config_patcher = patch.dict('sys.modules', {'config': self.mock_config})
        self.config_patcher.start()

        # Patch at the locations where they're imported
        self.rag_patcher = patch('rag.RAG', self.mock_rag_class)
        self.embedding_patcher = patch('service.embedding.embedding.OpenAI')
        self.embedding_config_patcher = patch('service.embedding.embedding.config', self.mock_config)

        self.rag_patcher.start()
        self.embedding_patcher.start()
        self.embedding_config_patcher.start()

        # Now import and patch server module
        import importlib
        import server
        importlib.reload(server)

        # Patch the rag_system directly
        server.rag_system = self.mock_rag_instance

        self.app = server.app
        self.client = self.app.test_client()
        self.server_module = server

    def tearDown(self):
        """Clean up patches."""
        self.config_patcher.stop()
        self.rag_patcher.stop()
        self.embedding_patcher.stop()
        self.embedding_config_patcher.stop()

    def test_query_endpoint_success(self):
        """Test successful query."""
        # Mock RAG response
        self.mock_rag_instance.query.return_value = [
            {"distance": 0.234, "index": 42},
            {"distance": 0.312, "index": 17}
        ]

        response = self.client.post('/query',
                                     data=json.dumps({"query": "test query"}),
                                     content_type='application/json')

        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn("response", data)
        self.assertEqual(len(data["response"]), 2)

    def test_query_endpoint_with_k_parameter(self):
        """Test query with custom k parameter."""
        self.mock_rag_instance.query.return_value = [
            {"distance": 0.1, "index": 1},
            {"distance": 0.2, "index": 2},
            {"distance": 0.3, "index": 3}
        ]

        response = self.client.post('/query',
                                     data=json.dumps({"query": "test", "k": 3}),
                                     content_type='application/json')

        self.assertEqual(response.status_code, 200)
        self.mock_rag_instance.query.assert_called_once_with("test", k=3)

    def test_query_endpoint_not_json(self):
        """Test error when request is not JSON."""
        response = self.client.post('/query',
                                     data="not json",
                                     content_type='text/plain')

        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertIn("error", data)
        self.assertIn("JSON", data["error"])

    def test_query_endpoint_empty_body(self):
        """Test error when request body is empty."""
        response = self.client.post('/query',
                                     data=json.dumps({}),
                                     content_type='application/json')

        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertIn("error", data)

    def test_query_endpoint_missing_query_field(self):
        """Test error when query field is missing."""
        response = self.client.post('/query',
                                     data=json.dumps({"other_field": "value"}),
                                     content_type='application/json')

        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertIn("error", data)
        self.assertIn("required", data["error"].lower())

    def test_query_endpoint_empty_query(self):
        """Test error when query is empty string."""
        response = self.client.post('/query',
                                     data=json.dumps({"query": ""}),
                                     content_type='application/json')

        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertIn("error", data)

    def test_query_endpoint_whitespace_query(self):
        """Test error when query is only whitespace."""
        response = self.client.post('/query',
                                     data=json.dumps({"query": "   "}),
                                     content_type='application/json')

        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertIn("error", data)

    def test_query_endpoint_non_string_query(self):
        """Test error when query is not a string."""
        response = self.client.post('/query',
                                     data=json.dumps({"query": 123}),
                                     content_type='application/json')

        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertIn("error", data)
        self.assertIn("string", data["error"].lower())

    def test_query_endpoint_too_long(self):
        """Test error when query exceeds max length."""
        # Set a low max length for this test
        self.mock_config.MAX_QUERY_LENGTH = 100

        long_query = "a" * 101
        response = self.client.post('/query',
                                     data=json.dumps({"query": long_query}),
                                     content_type='application/json')

        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertIn("error", data)
        self.assertIn("too long", data["error"].lower())

    def test_query_endpoint_invalid_k_type(self):
        """Test error when k is not an integer."""
        response = self.client.post('/query',
                                     data=json.dumps({"query": "test", "k": "five"}),
                                     content_type='application/json')

        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertIn("error", data)

    def test_query_endpoint_k_too_small(self):
        """Test error when k is less than 1."""
        response = self.client.post('/query',
                                     data=json.dumps({"query": "test", "k": 0}),
                                     content_type='application/json')

        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertIn("error", data)

    def test_query_endpoint_k_too_large(self):
        """Test error when k exceeds maximum."""
        self.mock_config.MAX_TOP_K = 20

        response = self.client.post('/query',
                                     data=json.dumps({"query": "test", "k": 21}),
                                     content_type='application/json')

        self.assertEqual(response.status_code, 400)
        data = json.loads(response.data)
        self.assertIn("error", data)

    def test_query_endpoint_internal_error(self):
        """Test handling of internal server errors."""
        self.mock_rag_instance.query.side_effect = Exception("Internal error")

        response = self.client.post('/query',
                                     data=json.dumps({"query": "test"}),
                                     content_type='application/json')

        self.assertEqual(response.status_code, 500)
        data = json.loads(response.data)
        self.assertIn("error", data)
        self.assertIn("Internal server error", data["error"])


if __name__ == '__main__':
    unittest.main()
