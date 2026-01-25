"""
Custom Document class for RAG Playground.

This module provides a CustomDocument class that serves as a generic type
for all content sources in the project. It supports hierarchical document
structures where parent Documents contain chunk Documents.
"""

from typing import Any, TYPE_CHECKING
from uuid import UUID, uuid4

if TYPE_CHECKING:
    from langchain_core.documents import Document as LangChainDocument
else:
    try:
        from langchain_core.documents import Document as LangChainDocument
    except ImportError:
        # Fallback for environments without langchain_core
        LangChainDocument = None

from utils.logger import get_logger

logger = get_logger(__name__)


class CustomDocument:
    """
    A project-specific Document class that serves as a generic type for all content sources.

    This class represents a hierarchical document structure where parent Documents
    contain chunk Documents. Each Document has a unique ID, metadata, raw content,
    and optionally references to parent Documents (for chunks).

    Attributes:
        document_id: Unique identifier for the document (UUID4 format)
        metadata: Key-value pairs containing document metadata
        chunks: List of chunk Documents (empty for chunk Documents)
        raw_content: Full raw content text
        parent_document_id: Reference to parent Document's ID (None for parents)
    """

    def __init__(
        self,
        document_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        chunks: list["CustomDocument"] | None = None,
        raw_content: str = "",
        parent_document_id: str | None = None,
    ):
        """
        Initialize a CustomDocument instance.

        Args:
            document_id: Unique identifier (UUID4). If None, generates a new UUID4.
            metadata: Document metadata dictionary. If None, uses empty dict.
            chunks: List of chunk Documents. If None, uses empty list.
            raw_content: Raw content text. Defaults to empty string.
            parent_document_id: Parent Document ID for chunks. None for parent Documents.

        Raises:
            ValueError: If document_id or parent_document_id is not a valid UUID4 format.
            TypeError: If metadata is not a dictionary or chunks is not a list.
        """
        # Generate UUID4 if not provided
        if document_id is None:
            document_id = str(uuid4())
            logger.debug(f"Generated document_id: {document_id}")

        # Validate document_id is valid UUID4
        try:
            UUID(document_id, version=4)
        except (ValueError, TypeError) as e:
            raise ValueError(f"document_id must be a valid UUID4 string: {e}") from e

        self._document_id = document_id

        # Validate and set metadata
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary")
        self._metadata = metadata

        # Validate and set chunks
        if chunks is None:
            chunks = []
        if not isinstance(chunks, list):
            raise TypeError("chunks must be a list")
        # Validate all chunks are CustomDocument instances
        for chunk in chunks:
            if not isinstance(chunk, CustomDocument):
                raise TypeError(
                    f"All chunks must be CustomDocument instances, got {type(chunk)}"
                )
        self._chunks = chunks

        # Set raw content
        if not isinstance(raw_content, str):
            raise TypeError("raw_content must be a string")
        self._raw_content = raw_content

        # Validate and set parent_document_id
        if parent_document_id is not None:
            try:
                UUID(parent_document_id, version=4)
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"parent_document_id must be a valid UUID4 string or None: {e}"
                ) from e
        self._parent_document_id = parent_document_id

        logger.debug(
            f"Created CustomDocument: id={self._document_id}, "
            f"chunks={len(self._chunks)}, parent_id={self._parent_document_id}"
        )

    @property
    def document_id(self) -> str:
        """
        Get the document ID (UUID4 format).

        Returns:
            str: UUID4 string representing the document ID
        """
        return self._document_id

    @property
    def metadata(self) -> dict[str, Any]:
        """
        Get the document metadata.

        Returns:
            dict[str, Any]: Metadata dictionary
        """
        return self._metadata

    @property
    def chunks(self) -> list["CustomDocument"]:
        """
        Get the list of chunk Documents.

        Returns:
            list[CustomDocument]: List of chunk Documents
        """
        return self._chunks

    @property
    def raw_content(self) -> str:
        """
        Get the raw content text.

        Returns:
            str: Raw content text
        """
        return self._raw_content

    @property
    def parent_document_id(self) -> str | None:
        """
        Get the parent Document ID reference.

        Returns:
            str | None: Parent document ID if this is a chunk, None if this is a parent
        """
        return self._parent_document_id

    def is_parent(self) -> bool:
        """
        Check if this Document is a parent (has chunks).

        Returns:
            bool: True if this is a parent Document, False if it's a chunk
        """
        return self._parent_document_id is None

    def is_chunk(self) -> bool:
        """
        Check if this Document is a chunk (has parent).

        Returns:
            bool: True if this is a chunk Document, False if it's a parent
        """
        return self._parent_document_id is not None

    def set_chunks(self, chunks: list["CustomDocument"]) -> None:
        """
        Set the chunks for this document.

        Args:
            chunks: List of CustomDocument instances to set as chunks.

        Raises:
            TypeError: If chunks is not a list or contains non-CustomDocument items.
        """
        if not isinstance(chunks, list):
            raise TypeError("chunks must be a list")
        for chunk in chunks:
            if not isinstance(chunk, CustomDocument):
                raise TypeError(
                    f"All chunks must be CustomDocument instances, got {type(chunk)}"
                )
        self._chunks = chunks

    def to_langchain_document(self) -> LangChainDocument:
        """
        Convert this CustomDocument to a LangChain Document.

        Returns:
            LangChainDocument: LangChain Document instance
        """
        return LangChainDocument(
            page_content=self._raw_content, metadata=self._metadata.copy()
        )

    @classmethod
    def from_langchain_document(
        cls,
        doc: "LangChainDocument",
        document_id: str | None = None,
        parent_document_id: str | None = None,
    ) -> "CustomDocument":
        """
        Create a CustomDocument from a LangChain Document.

        Args:
            doc: LangChain Document to convert
            document_id: Optional document ID (generated if not provided)
            parent_document_id: Optional parent document ID

        Returns:
            CustomDocument: CustomDocument instance

        Raises:
            ImportError: If langchain_core is not installed
        """
        if LangChainDocument is None:
            raise ImportError(
                "langchain_core is required for from_langchain_document(). "
                "Install it with: pip install langchain-core"
            )
        return cls(
            document_id=document_id,
            metadata=doc.metadata.copy() if doc.metadata else {},
            chunks=[],
            raw_content=doc.page_content,
            parent_document_id=parent_document_id,
        )
