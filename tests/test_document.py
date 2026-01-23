"""Unit tests for CustomDocument class."""

import unittest
from unittest.mock import Mock, patch, MagicMock
from uuid import UUID, uuid4

# Conditional import for LangChain Document (may not be available in test environment)
try:
    from langchain_core.documents import Document as LangChainDocument

    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False

    # Create a mock class for testing
    class LangChainDocument:
        def __init__(self, page_content="", metadata=None):
            self.page_content = page_content
            self.metadata = metadata or {}


from models.document import CustomDocument


class TestCustomDocument(unittest.TestCase):
    """Test the CustomDocument class."""

    def test_custom_document_creation_with_required_fields(self):
        """Test CustomDocument creation with all required fields."""
        document_id = str(uuid4())
        metadata = {
            "source": "https://example.com/page",
            "title": "Test Page",
            "description": "Test description",
            "headings": ["Heading 1", "Heading 2"],
            "fetched_at": "2026-01-22T12:00:00",
        }
        raw_content = "This is test content."

        doc = CustomDocument(
            document_id=document_id,
            metadata=metadata,
            chunks=[],
            raw_content=raw_content,
            parent_document_id=None,
        )

        self.assertEqual(doc.document_id, document_id)
        self.assertEqual(doc.metadata, metadata)
        self.assertEqual(doc.chunks, [])
        self.assertEqual(doc.raw_content, raw_content)
        self.assertIsNone(doc.parent_document_id)

    def test_custom_document_document_id_generation_uuid4(self):
        """Test that document_id is generated as UUID4 if not provided."""
        metadata = {"source": "https://example.com", "title": "Test"}
        doc = CustomDocument(
            document_id=None,
            metadata=metadata,
            chunks=[],
            raw_content="Content",
            parent_document_id=None,
        )

        # Verify it's a valid UUID4
        try:
            UUID(doc.document_id, version=4)
        except ValueError:
            self.fail("document_id is not a valid UUID4")

        # Verify it's a string
        self.assertIsInstance(doc.document_id, str)

    def test_custom_document_metadata_validation(self):
        """Test CustomDocument metadata validation."""
        # Valid metadata
        valid_metadata = {
            "source": "https://example.com",
            "title": "Test",
            "description": "Description",
            "headings": ["H1"],
            "fetched_at": "2026-01-22T12:00:00",
        }

        doc = CustomDocument(
            document_id=str(uuid4()),
            metadata=valid_metadata,
            chunks=[],
            raw_content="Content",
            parent_document_id=None,
        )

        self.assertEqual(doc.metadata, valid_metadata)

        # Invalid metadata (not a dict)
        with self.assertRaises((TypeError, ValueError)):
            CustomDocument(
                document_id=str(uuid4()),
                metadata="not a dict",  # type: ignore
                chunks=[],
                raw_content="Content",
                parent_document_id=None,
            )

    def test_custom_document_chunks_property_empty_list_for_chunks(self):
        """Test that chunk Documents have empty chunks list."""
        parent_id = str(uuid4())
        chunk_id = str(uuid4())

        parent = CustomDocument(
            document_id=parent_id,
            metadata={"source": "https://example.com", "title": "Parent"},
            chunks=[],
            raw_content="Parent content",
            parent_document_id=None,
        )

        chunk = CustomDocument(
            document_id=chunk_id,
            metadata={"source": "https://example.com", "title": "Parent"},
            chunks=[],  # Chunks have empty chunks list
            raw_content="Chunk content",
            parent_document_id=parent_id,
        )

        # Add chunk to parent
        parent.chunks.append(chunk)

        self.assertEqual(len(parent.chunks), 1)
        self.assertEqual(len(chunk.chunks), 0)  # Chunk has empty chunks list
        self.assertTrue(parent.is_parent())
        self.assertTrue(chunk.is_chunk())

    def test_custom_document_parent_document_id_validation(self):
        """Test CustomDocument parent_document_id validation."""
        parent_id = str(uuid4())
        chunk_id = str(uuid4())

        parent = CustomDocument(
            document_id=parent_id,
            metadata={"source": "https://example.com", "title": "Parent"},
            chunks=[],
            raw_content="Parent content",
            parent_document_id=None,  # Parent has None
        )

        chunk = CustomDocument(
            document_id=chunk_id,
            metadata={"source": "https://example.com", "title": "Parent"},
            chunks=[],
            raw_content="Chunk content",
            parent_document_id=parent_id,  # Chunk references parent
        )

        self.assertIsNone(parent.parent_document_id)
        self.assertEqual(chunk.parent_document_id, parent_id)

        # Invalid parent_document_id (not a valid UUID)
        with self.assertRaises((ValueError, TypeError)):
            CustomDocument(
                document_id=str(uuid4()),
                metadata={"source": "https://example.com", "title": "Test"},
                chunks=[],
                raw_content="Content",
                parent_document_id="not-a-uuid",  # Invalid UUID
            )

    def test_custom_document_is_parent_method(self):
        """Test CustomDocument is_parent() method."""
        parent_id = str(uuid4())
        chunk_id = str(uuid4())

        parent = CustomDocument(
            document_id=parent_id,
            metadata={"source": "https://example.com", "title": "Parent"},
            chunks=[],
            raw_content="Parent content",
            parent_document_id=None,
        )

        chunk = CustomDocument(
            document_id=chunk_id,
            metadata={"source": "https://example.com", "title": "Parent"},
            chunks=[],
            raw_content="Chunk content",
            parent_document_id=parent_id,
        )

        # Add chunk to parent
        parent.chunks.append(chunk)

        self.assertTrue(parent.is_parent())
        self.assertFalse(chunk.is_parent())

    def test_custom_document_is_chunk_method(self):
        """Test CustomDocument is_chunk() method."""
        parent_id = str(uuid4())
        chunk_id = str(uuid4())

        parent = CustomDocument(
            document_id=parent_id,
            metadata={"source": "https://example.com", "title": "Parent"},
            chunks=[],
            raw_content="Parent content",
            parent_document_id=None,
        )

        chunk = CustomDocument(
            document_id=chunk_id,
            metadata={"source": "https://example.com", "title": "Parent"},
            chunks=[],
            raw_content="Chunk content",
            parent_document_id=parent_id,
        )

        self.assertFalse(parent.is_chunk())
        self.assertTrue(chunk.is_chunk())

    def test_custom_document_to_langchain_document_conversion(self):
        """Test CustomDocument to_langchain_document() conversion."""
        metadata = {
            "source": "https://example.com",
            "title": "Test",
            "description": "Description",
            "headings": ["H1"],
            "fetched_at": "2026-01-22T12:00:00",
        }

        doc = CustomDocument(
            document_id=str(uuid4()),
            metadata=metadata,
            chunks=[],
            raw_content="Test content",
            parent_document_id=None,
        )

        if LANGCHAIN_AVAILABLE:
            langchain_doc = doc.to_langchain_document()
            self.assertIsInstance(langchain_doc, LangChainDocument)
            self.assertEqual(langchain_doc.page_content, "Test content")
            self.assertEqual(langchain_doc.metadata, metadata)
        else:
            # Skip test if langchain_core is not available
            self.skipTest("langchain_core is not installed")

    def test_custom_document_from_langchain_document_conversion(self):
        """Test CustomDocument from_langchain_document() class method."""
        metadata = {
            "source": "https://example.com",
            "title": "Test",
            "description": "Description",
            "headings": ["H1"],
            "fetched_at": "2026-01-22T12:00:00",
        }

        if LANGCHAIN_AVAILABLE:
            langchain_doc = LangChainDocument(
                page_content="Test content", metadata=metadata
            )

            custom_doc = CustomDocument.from_langchain_document(langchain_doc)

            self.assertIsInstance(custom_doc, CustomDocument)
            self.assertEqual(custom_doc.raw_content, "Test content")
            self.assertEqual(custom_doc.metadata, metadata)
            self.assertIsNotNone(custom_doc.document_id)
            # Verify document_id is valid UUID4
            try:
                UUID(custom_doc.document_id, version=4)
            except ValueError:
                self.fail("document_id is not a valid UUID4")
        else:
            # Skip test if langchain_core is not available
            self.skipTest("langchain_core is not installed")


if __name__ == "__main__":
    unittest.main()
