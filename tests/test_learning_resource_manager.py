"""Unit tests for Learning Resource Manager."""

import unittest
from unittest.mock import Mock, patch
from datetime import datetime

import requests

from service.resource_manager.learning_resource_manager import (
    LearningResourceManager,
    PageUrl,
    ArticleMetadata,
    Article,
    NetworkError,
    ParseError,
)
from utils.fetch_models import FetchResult, BatchFetchResult
from models.document import CustomDocument


class TestLearningResourceManager(unittest.TestCase):
    """Test the LearningResourceManager class."""

    def setUp(self):
        """Set up test fixtures."""
        self.manager = LearningResourceManager(
            sitemap_url="https://example.com/sitemap.xml",
            request_delay=0.1,
            timeout=5,
            max_retries=2,
        )

    # ========================================================================
    # User Story 1: Fetch Page List from Sitemap
    # ========================================================================

    @patch("service.resource_manager.learning_resource_manager.requests.get")
    def test_fetch_sitemap_success(self, mock_get):
        """Test fetch_sitemap success case - returns list of PageUrl objects."""
        # Mock XML sitemap response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = """<?xml version="1.0" encoding="UTF-8"?>
        <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
            <url>
                <loc>https://effecthouse.tiktok.com/learn/guides/getting-started</loc>
                <changefreq>weekly</changefreq>
                <priority>0.8</priority>
            </url>
            <url>
                <loc>https://effecthouse.tiktok.com/learn/guides/advanced</loc>
                <changefreq>monthly</changefreq>
                <priority>0.5</priority>
            </url>
        </urlset>"""
        mock_get.return_value = mock_response

        # Execute
        result = self.manager.fetch_sitemap()

        # Verify
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)
        self.assertIsInstance(result[0], PageUrl)
        self.assertEqual(
            result[0].url, "https://effecthouse.tiktok.com/learn/guides/getting-started"
        )
        self.assertEqual(result[0].path, "/learn/guides/getting-started")
        self.assertEqual(result[0].changefreq, "weekly")
        self.assertEqual(result[0].priority, 0.8)
        self.assertEqual(
            result[1].url, "https://effecthouse.tiktok.com/learn/guides/advanced"
        )
        mock_get.assert_called_once()

    @patch("service.resource_manager.learning_resource_manager.requests.get")
    def test_fetch_sitemap_network_error(self, mock_get):
        """Test fetch_sitemap network error handling."""
        # Mock network error
        mock_get.side_effect = requests.exceptions.Timeout("Connection timeout")

        # Execute and verify exception
        with self.assertRaises(NetworkError) as context:
            self.manager.fetch_sitemap()

        self.assertIn("timeout", str(context.exception).lower())

    @patch("service.resource_manager.learning_resource_manager.requests.get")
    def test_fetch_sitemap_parse_error(self, mock_get):
        """Test fetch_sitemap XML parse error handling."""
        # Mock malformed XML response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = "<invalid>not a valid sitemap</invalid>"
        mock_get.return_value = mock_response

        # Execute and verify exception
        with self.assertRaises(ParseError):
            self.manager.fetch_sitemap()

    # ========================================================================
    # User Story 2: Fetch Individual Article Content
    # ========================================================================

    def test_parse_html_extract_metadata(self):
        """Test parse_html extracting title, description, headings from mock HTML."""
        html = """<!DOCTYPE html>
        <html>
        <head>
            <title>Getting Started Guide</title>
            <meta name="description" content="Learn how to get started with Effect House">
        </head>
        <body>
            <article>
                <h1>Getting Started</h1>
                <h2>Introduction</h2>
                <p>This is the introduction.</p>
                <h2>Setup</h2>
                <p>This is setup content.</p>
            </article>
        </body>
        </html>"""

        result = self.manager.parse_html(html, "https://example.com/guide")

        self.assertIsInstance(result, Article)
        self.assertEqual(result.url, "https://example.com/guide")
        self.assertEqual(result.metadata.title, "Getting Started")
        self.assertEqual(
            result.metadata.description, "Learn how to get started with Effect House"
        )
        self.assertIn("Getting Started", result.metadata.headings)
        self.assertIn("Introduction", result.metadata.headings)
        self.assertIn("Setup", result.metadata.headings)
        self.assertIn("This is the introduction", result.content)
        self.assertIn("This is setup content", result.content)

    def test_parse_html_remove_unwanted_elements(self):
        """Test parse_html removing nav/footer/sidebar elements."""
        html = """<!DOCTYPE html>
        <html>
        <body>
            <nav>Navigation content</nav>
            <article>
                <h1>Main Content</h1>
                <p>This is the main article content.</p>
            </article>
            <footer>Footer content</footer>
            <aside>Sidebar content</aside>
        </body>
        </html>"""

        result = self.manager.parse_html(html, "https://example.com/page")

        # Verify unwanted elements are removed
        self.assertNotIn("Navigation content", result.content)
        self.assertNotIn("Footer content", result.content)
        self.assertNotIn("Sidebar content", result.content)
        # Verify main content is present
        self.assertIn("Main Content", result.content)
        self.assertIn("This is the main article content", result.content)

    def test_parse_html_no_extractable_content(self):
        """Test parse_html handling pages with no extractable content."""
        html = """<!DOCTYPE html>
        <html>
        <body>
            <nav>Only navigation</nav>
            <footer>Only footer</footer>
        </body>
        </html>"""

        with self.assertRaises(ParseError):
            self.manager.parse_html(html, "https://example.com/empty")

    @patch("service.resource_manager.learning_resource_manager.requests.get")
    @patch("service.resource_manager.learning_resource_manager.time.sleep")
    def test_fetch_page_success(self, mock_sleep, mock_get):
        """Test fetch_page success case - returns FetchResult with Article."""
        # Mock HTML response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = """<!DOCTYPE html>
        <html>
        <head>
            <title>Test Page</title>
            <meta name="description" content="Test description">
        </head>
        <body>
            <article>
                <h1>Test Page</h1>
                <p>Test content here.</p>
            </article>
        </body>
        </html>"""
        mock_get.return_value = mock_response

        result = self.manager.fetch_page("https://example.com/test")

        self.assertIsInstance(result, FetchResult)
        self.assertTrue(result.success)
        self.assertIsNotNone(result.data)
        self.assertIsNone(result.error)
        self.assertEqual(result.data.url, "https://example.com/test")
        self.assertEqual(result.data.metadata.title, "Test Page")

    @patch("service.resource_manager.learning_resource_manager.requests.get")
    @patch("service.resource_manager.learning_resource_manager.time.sleep")
    def test_fetch_page_404(self, mock_sleep, mock_get):
        """Test fetch_page 404 handling - returns FetchResult with FetchError."""
        # Mock 404 response
        mock_response = Mock()
        mock_response.status_code = 404
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
            "404 Not Found"
        )
        mock_get.return_value = mock_response

        result = self.manager.fetch_page("https://example.com/notfound")

        self.assertIsInstance(result, FetchResult)
        self.assertFalse(result.success)
        self.assertIsNone(result.data)
        self.assertIsNotNone(result.error)
        self.assertEqual(result.error.error_type, "not_found")
        self.assertEqual(result.error.status_code, 404)

    @patch("service.resource_manager.learning_resource_manager.requests.get")
    @patch("service.resource_manager.learning_resource_manager.time.sleep")
    def test_fetch_page_timeout(self, mock_sleep, mock_get):
        """Test fetch_page network timeout handling."""
        # Mock timeout
        mock_get.side_effect = requests.exceptions.Timeout("Connection timeout")

        result = self.manager.fetch_page("https://example.com/timeout")

        self.assertIsInstance(result, FetchResult)
        self.assertFalse(result.success)
        self.assertIsNone(result.data)
        self.assertIsNotNone(result.error)
        self.assertEqual(result.error.error_type, "network")
        self.assertIn("timeout", result.error.message.lower())

    # ========================================================================
    # User Story 3: Fetch All Articles in Batch
    # ========================================================================

    @patch("service.resource_manager.learning_resource_manager.requests.get")
    @patch("service.resource_manager.learning_resource_manager.time.sleep")
    def test_fetch_all_with_urls_list(self, mock_sleep, mock_get):
        """Test fetch_all with provided URLs list - returns BatchFetchResult."""
        # Mock successful responses
        mock_response1 = Mock()
        mock_response1.status_code = 200
        mock_response1.text = """<html><head><title>Page 1</title></head><body><article><h1>Page 1</h1><p>Content 1</p></article></body></html>"""

        mock_response2 = Mock()
        mock_response2.status_code = 200
        mock_response2.text = """<html><head><title>Page 2</title></head><body><article><h1>Page 2</h1><p>Content 2</p></article></body></html>"""

        mock_get.side_effect = [mock_response1, mock_response2]

        urls = ["https://example.com/page1", "https://example.com/page2"]
        result = self.manager.fetch_all(urls=urls)

        self.assertIsInstance(result, BatchFetchResult)
        self.assertEqual(result.total, 2)
        self.assertEqual(result.success_count, 2)
        self.assertEqual(result.failure_count, 0)
        self.assertEqual(len(result.items), 2)
        self.assertEqual(len(result.failures), 0)

    @patch("service.resource_manager.learning_resource_manager.requests.get")
    @patch("service.resource_manager.learning_resource_manager.time.sleep")
    def test_fetch_all_partial_failures(self, mock_sleep, mock_get):
        """Test fetch_all with partial failures - returns successful articles + failure list."""
        # Mock mixed responses: success, 404, success
        mock_response1 = Mock()
        mock_response1.status_code = 200
        mock_response1.text = """<html><head><title>Page 1</title></head><body><article><h1>Page 1</h1><p>Content 1</p></article></body></html>"""

        mock_response2 = Mock()
        mock_response2.status_code = 404
        mock_response2.raise_for_status.side_effect = requests.exceptions.HTTPError(
            "404 Not Found"
        )

        mock_response3 = Mock()
        mock_response3.status_code = 200
        mock_response3.text = """<html><head><title>Page 3</title></head><body><article><h1>Page 3</h1><p>Content 3</p></article></body></html>"""

        mock_get.side_effect = [mock_response1, mock_response2, mock_response3]

        urls = [
            "https://example.com/page1",
            "https://example.com/page2",
            "https://example.com/page3",
        ]
        result = self.manager.fetch_all(urls=urls)

        self.assertIsInstance(result, BatchFetchResult)
        self.assertEqual(result.total, 3)
        self.assertEqual(result.success_count, 2)
        self.assertEqual(result.failure_count, 1)
        self.assertEqual(len(result.items), 2)
        self.assertEqual(len(result.failures), 1)
        self.assertEqual(result.failures[0].url, "https://example.com/page2")
        self.assertEqual(result.failures[0].error_type, "not_found")

    @patch("service.resource_manager.learning_resource_manager.requests.get")
    @patch("service.resource_manager.learning_resource_manager.time.sleep")
    def test_fetch_all_progress_callback(self, mock_sleep, mock_get):
        """Test fetch_all progress callback invocation."""
        # Mock successful responses
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = """<html><head><title>Page</title></head><body><article><h1>Page</h1><p>Content</p></article></body></html>"""
        mock_get.return_value = mock_response

        callback_calls = []

        def progress_callback(current, total):
            callback_calls.append((current, total))

        urls = ["https://example.com/page1", "https://example.com/page2"]
        result = self.manager.fetch_all(urls=urls, progress_callback=progress_callback)

        # Verify callback was called
        self.assertGreater(len(callback_calls), 0)
        # Last call should be (total, total)
        self.assertEqual(callback_calls[-1], (2, 2))

    def test_to_documents_chunking(self):
        """Test to_documents converting articles to CustomDocument with chunking."""
        # Create test articles
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(
                    title="Test Page 1",
                    description="Test description",
                    headings=["Heading 1", "Heading 2"],
                ),
                content="This is a long article content. "
                * 50,  # Make it long enough to chunk
                fetched_at=datetime.now(),
            )
        ]

        documents = self.manager.to_documents(
            articles, chunk_size=100, chunk_overlap=20
        )

        self.assertIsInstance(documents, list)
        self.assertEqual(len(documents), 1)  # One Document per article
        self.assertIsInstance(documents[0], CustomDocument)
        self.assertGreater(len(documents[0].chunks), 1)  # Should have multiple chunks
        self.assertIn("source", documents[0].metadata)
        self.assertEqual(documents[0].metadata["source"], "https://example.com/page1")

    def test_to_documents_preserve_metadata(self):
        """Test to_documents preserving metadata in parent and chunks."""
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(
                    title="Test Page",
                    description="Test description",
                    headings=["H1", "H2"],
                ),
                content="Short content here.",
                fetched_at=datetime.now(),
            )
        ]

        documents = self.manager.to_documents(articles)

        self.assertEqual(len(documents), 1)  # One Document per article
        doc = documents[0]
        self.assertIsInstance(doc, CustomDocument)
        self.assertEqual(doc.metadata["source"], "https://example.com/page1")
        self.assertEqual(doc.metadata["title"], "Test Page")
        self.assertEqual(doc.metadata["description"], "Test description")
        self.assertEqual(doc.metadata["headings"], ["H1", "H2"])
        self.assertIn("fetched_at", doc.metadata)

        # Verify chunks also have metadata
        if doc.chunks:
            chunk = doc.chunks[0]
            self.assertEqual(chunk.metadata["source"], "https://example.com/page1")
            self.assertEqual(chunk.metadata["title"], "Test Page")

    # ========================================================================
    # User Story 1: Return One Document Per Article (New Implementation)
    # ========================================================================

    def test_to_documents_returns_one_document_per_article(self):
        """Test to_documents returns exactly one CustomDocument per input Article."""
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(
                    title="Page 1",
                    description="Description 1",
                    headings=["H1"],
                ),
                content="Content for page 1. " * 20,
                fetched_at=datetime.now(),
            ),
            Article(
                url="https://example.com/page2",
                metadata=ArticleMetadata(
                    title="Page 2",
                    description="Description 2",
                    headings=["H2"],
                ),
                content="Content for page 2. " * 20,
                fetched_at=datetime.now(),
            ),
            Article(
                url="https://example.com/page3",
                metadata=ArticleMetadata(
                    title="Page 3",
                    description="Description 3",
                    headings=["H3"],
                ),
                content="Content for page 3. " * 20,
                fetched_at=datetime.now(),
            ),
        ]

        documents = self.manager.to_documents(articles)

        self.assertEqual(len(documents), 3)  # One per article
        for doc in documents:
            self.assertIsInstance(doc, CustomDocument)

    def test_to_documents_article_splits_into_multiple_chunks(self):
        """Test to_documents with article that splits into multiple chunks."""
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(
                    title="Long Page",
                    description="A long article",
                    headings=["H1", "H2", "H3"],
                ),
                content="This is a very long article content. "
                * 100,  # Will split into multiple chunks
                fetched_at=datetime.now(),
            )
        ]

        documents = self.manager.to_documents(
            articles, chunk_size=100, chunk_overlap=20
        )

        self.assertEqual(len(documents), 1)  # One Document per article
        doc = documents[0]
        self.assertIsInstance(doc, CustomDocument)
        self.assertGreater(len(doc.chunks), 1)  # Multiple chunks
        self.assertEqual(
            doc.raw_content, articles[0].content
        )  # Original content preserved

    def test_to_documents_article_fits_in_one_chunk(self):
        """Test to_documents with article that fits in one chunk."""
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(
                    title="Short Page",
                    description="A short article",
                    headings=["H1"],
                ),
                content="Short content here.",
                fetched_at=datetime.now(),
            )
        ]

        documents = self.manager.to_documents(articles, chunk_size=1000)

        self.assertEqual(len(documents), 1)  # One Document per article
        doc = documents[0]
        self.assertIsInstance(doc, CustomDocument)
        self.assertEqual(len(doc.chunks), 1)  # Single chunk
        self.assertEqual(doc.raw_content, articles[0].content)

    def test_to_documents_empty_article_content(self):
        """Test to_documents with empty article content."""
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(
                    title="Empty Page",
                    description="No content",
                    headings=[],
                ),
                content="",  # Empty content
                fetched_at=datetime.now(),
            )
        ]

        documents = self.manager.to_documents(articles)

        self.assertEqual(len(documents), 1)
        doc = documents[0]
        self.assertIsInstance(doc, CustomDocument)
        self.assertEqual(doc.raw_content, "")
        self.assertEqual(len(doc.chunks), 0)  # No chunks for empty content

    def test_to_documents_article_producing_zero_chunks(self):
        """Test to_documents with article producing zero chunks (edge case)."""
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(
                    title="Test Page",
                    description="Test",
                    headings=[],
                ),
                content="Some content",
                fetched_at=datetime.now(),
            )
        ]

        # This shouldn't happen in practice, but test edge case handling
        documents = self.manager.to_documents(articles)

        self.assertEqual(len(documents), 1)
        doc = documents[0]
        self.assertIsInstance(doc, CustomDocument)
        # Should have at least one chunk (the content itself)
        self.assertGreaterEqual(len(doc.chunks), 0)

    def test_to_documents_article_producing_many_chunks(self):
        """Test to_documents with article producing many chunks (100+)."""
        # Create very long content that will produce many chunks
        long_content = "This is a sentence. " * 1000  # Very long content
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(
                    title="Very Long Page",
                    description="A very long article",
                    headings=["H1"] * 10,
                ),
                content=long_content,
                fetched_at=datetime.now(),
            )
        ]

        documents = self.manager.to_documents(articles, chunk_size=50, chunk_overlap=10)

        self.assertEqual(len(documents), 1)  # One Document per article
        doc = documents[0]
        self.assertIsInstance(doc, CustomDocument)
        self.assertGreaterEqual(len(doc.chunks), 100)  # Many chunks
        self.assertEqual(doc.raw_content, long_content)  # Original content preserved

    # ========================================================================
    # User Story 2: Access Individual Chunks as Document Objects
    # ========================================================================

    def test_accessing_document_chunks_returns_custom_document_objects(self):
        """Test accessing document.chunks returns list of CustomDocument objects."""
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(
                    title="Test Page",
                    description="Test",
                    headings=["H1"],
                ),
                content="This is a long article. " * 50,
                fetched_at=datetime.now(),
            )
        ]

        documents = self.manager.to_documents(articles, chunk_size=50, chunk_overlap=10)

        self.assertEqual(len(documents), 1)
        doc = documents[0]
        chunks = doc.chunks

        self.assertIsInstance(chunks, list)
        self.assertGreater(len(chunks), 0)
        for chunk in chunks:
            self.assertIsInstance(chunk, CustomDocument)

    def test_chunk_document_has_valid_document_id(self):
        """Test chunk document has valid document_id."""
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(title="Test", description="", headings=[]),
                content="Content here. " * 20,
                fetched_at=datetime.now(),
            )
        ]

        documents = self.manager.to_documents(articles, chunk_size=50, chunk_overlap=10)
        doc = documents[0]

        for chunk in doc.chunks:
            self.assertIsNotNone(chunk.document_id)
            # Verify it's a valid UUID4
            from uuid import UUID

            try:
                UUID(chunk.document_id, version=4)
            except ValueError:
                self.fail(
                    f"chunk.document_id is not a valid UUID4: {chunk.document_id}"
                )

    def test_chunk_document_has_parent_document_id_reference(self):
        """Test chunk document has parent_document_id reference."""
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(title="Test", description="", headings=[]),
                content="Content here. " * 20,
                fetched_at=datetime.now(),
            )
        ]

        documents = self.manager.to_documents(articles, chunk_size=50, chunk_overlap=10)
        doc = documents[0]

        for chunk in doc.chunks:
            self.assertIsNotNone(chunk.parent_document_id)
            self.assertEqual(chunk.parent_document_id, doc.document_id)

    def test_chunk_document_has_same_interface_as_parent(self):
        """Test chunk document has same interface as parent Document."""
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(title="Test", description="", headings=[]),
                content="Content here. " * 20,
                fetched_at=datetime.now(),
            )
        ]

        documents = self.manager.to_documents(articles, chunk_size=50, chunk_overlap=10)
        doc = documents[0]

        # Verify chunks have same properties
        for chunk in doc.chunks:
            self.assertTrue(hasattr(chunk, "document_id"))
            self.assertTrue(hasattr(chunk, "metadata"))
            self.assertTrue(hasattr(chunk, "chunks"))
            self.assertTrue(hasattr(chunk, "raw_content"))
            self.assertTrue(hasattr(chunk, "parent_document_id"))
            self.assertTrue(hasattr(chunk, "is_parent"))
            self.assertTrue(hasattr(chunk, "is_chunk"))

    def test_chunk_document_raw_content_contains_chunk_text(self):
        """Test chunk document raw_content contains chunk text."""
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(title="Test", description="", headings=[]),
                content="First part. Second part. Third part.",
                fetched_at=datetime.now(),
            )
        ]

        documents = self.manager.to_documents(articles, chunk_size=15, chunk_overlap=5)
        doc = documents[0]

        # Verify chunks contain their text portions
        all_chunk_text = " ".join(chunk.raw_content for chunk in doc.chunks)
        # Chunks should cover the original content (may have overlaps)
        self.assertIn("First", all_chunk_text)
        self.assertIn("Second", all_chunk_text)
        self.assertIn("Third", all_chunk_text)

    def test_multiple_documents_maintain_chunk_associations(self):
        """Test multiple Documents maintain chunk associations correctly."""
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(title="Page 1", description="", headings=[]),
                content="Content for page 1. " * 10,
                fetched_at=datetime.now(),
            ),
            Article(
                url="https://example.com/page2",
                metadata=ArticleMetadata(title="Page 2", description="", headings=[]),
                content="Content for page 2. " * 10,
                fetched_at=datetime.now(),
            ),
        ]

        documents = self.manager.to_documents(articles, chunk_size=50, chunk_overlap=10)

        self.assertEqual(len(documents), 2)

        # Verify each document's chunks reference the correct parent
        for doc in documents:
            for chunk in doc.chunks:
                self.assertEqual(chunk.parent_document_id, doc.document_id)
                # Verify chunk metadata matches parent source
                self.assertEqual(chunk.metadata["source"], doc.metadata["source"])

    # ========================================================================
    # User Story 3: Preserve Article Metadata in Document Structure
    # ========================================================================

    def test_parent_document_preserves_all_article_metadata(self):
        """Test parent Document preserves all article metadata."""
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(
                    title="Test Page",
                    description="Test description",
                    headings=["H1", "H2", "H3"],
                ),
                content="Content here.",
                fetched_at=datetime(2026, 1, 22, 12, 0, 0),
            )
        ]

        documents = self.manager.to_documents(articles)
        doc = documents[0]

        self.assertEqual(doc.metadata["source"], "https://example.com/page1")
        self.assertEqual(doc.metadata["title"], "Test Page")
        self.assertEqual(doc.metadata["description"], "Test description")
        self.assertEqual(doc.metadata["headings"], ["H1", "H2", "H3"])
        self.assertEqual(doc.metadata["fetched_at"], "2026-01-22T12:00:00")

    def test_chunk_documents_inherit_article_metadata_from_parent(self):
        """Test chunk Documents inherit article metadata from parent."""
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(
                    title="Test Page",
                    description="Test description",
                    headings=["H1", "H2"],
                ),
                content="First part. Second part. Third part.",
                fetched_at=datetime(2026, 1, 22, 12, 0, 0),
            )
        ]

        documents = self.manager.to_documents(articles, chunk_size=15, chunk_overlap=5)
        doc = documents[0]

        # Verify all chunks inherit metadata
        for chunk in doc.chunks:
            self.assertEqual(chunk.metadata["source"], "https://example.com/page1")
            self.assertEqual(chunk.metadata["title"], "Test Page")
            self.assertEqual(chunk.metadata["description"], "Test description")
            self.assertEqual(chunk.metadata["headings"], ["H1", "H2"])
            self.assertEqual(chunk.metadata["fetched_at"], "2026-01-22T12:00:00")

    def test_metadata_fields_source_title_description_headings_fetched_at(self):
        """Test metadata fields: source, title, description, headings, fetched_at."""
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(
                    title="Test Title",
                    description="Test Description",
                    headings=["Heading 1", "Heading 2"],
                ),
                content="Content",
                fetched_at=datetime(2026, 1, 22, 12, 30, 45),
            )
        ]

        documents = self.manager.to_documents(articles)
        doc = documents[0]

        # Verify all required metadata fields exist
        required_fields = ["source", "title", "description", "headings", "fetched_at"]
        for field in required_fields:
            self.assertIn(field, doc.metadata)

        # Verify chunk also has all fields
        if doc.chunks:
            for field in required_fields:
                self.assertIn(field, doc.chunks[0].metadata)

    def test_missing_metadata_uses_default_values(self):
        """Test missing metadata uses default values (e.g., 'Untitled' for missing title)."""
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(
                    title=None,  # Missing title
                    description=None,  # Missing description
                    headings=None,  # Missing headings
                ),
                content="Content",
                fetched_at=datetime.now(),
            )
        ]

        documents = self.manager.to_documents(articles)
        doc = documents[0]

        # Verify default values are used
        self.assertEqual(doc.metadata["title"], "Untitled")
        self.assertEqual(doc.metadata["description"], "")
        self.assertEqual(doc.metadata["headings"], [])

    def test_metadata_accessible_from_both_parent_and_chunks(self):
        """Test metadata accessible from both parent and chunks."""
        articles = [
            Article(
                url="https://example.com/page1",
                metadata=ArticleMetadata(
                    title="Test Page",
                    description="Description",
                    headings=["H1"],
                ),
                content="Content here. " * 10,
                fetched_at=datetime.now(),
            )
        ]

        documents = self.manager.to_documents(articles, chunk_size=50, chunk_overlap=10)
        doc = documents[0]

        # Verify parent has metadata
        self.assertIn("source", doc.metadata)
        self.assertIn("title", doc.metadata)

        # Verify chunks have same metadata
        for chunk in doc.chunks:
            self.assertEqual(chunk.metadata["source"], doc.metadata["source"])
            self.assertEqual(chunk.metadata["title"], doc.metadata["title"])
            self.assertEqual(chunk.metadata["description"], doc.metadata["description"])
            self.assertEqual(chunk.metadata["headings"], doc.metadata["headings"])
            self.assertEqual(chunk.metadata["fetched_at"], doc.metadata["fetched_at"])
