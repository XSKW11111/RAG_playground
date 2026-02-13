"""
Learning Resource Manager

Fetches and parses Effect House documentation for RAG indexing.
"""

from datetime import datetime
from typing import Callable
import time
import xml.etree.ElementTree as ET
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.logger import get_logger
from utils.fetch_models import FetchError, FetchResult, BatchFetchResult
from utils.request_util import get_http_error_type
from utils.errors import NetworkError, ParseError
from models.document import CustomDocument
from models.article import PageUrl, ArticleMetadata, Article

logger = get_logger(__name__)


# ============================================================================
# Exceptions
# ============================================================================


# ============================================================================
# Learning Resource Manager
# ============================================================================


class LearningResourceManager:
    """Fetches and parses Effect House documentation for RAG indexing."""

    def __init__(
        self,
        sitemap_url: str = "https://effecthouse.tiktok.com/learn/sitemap.xml",
        request_delay: float = 0.5,
        timeout: int = 30,
        max_retries: int = 3,
    ):
        """
        Initialize the resource manager with configuration.

        Args:
            sitemap_url: URL of the sitemap to fetch.
            request_delay: Seconds to wait between requests.
            timeout: Request timeout in seconds.
            max_retries: Maximum retry attempts for failed requests.
        """
        self.sitemap_url = sitemap_url
        self.request_delay = request_delay
        self.timeout = timeout
        self.max_retries = max_retries

    def _sitemap_candidates(self) -> list[str]:
        """
        Return ordered candidate sitemap URLs.

        This handles common typos such as `/learns/sitemap.xml` by automatically
        trying `/learn/sitemap.xml` as a fallback.
        """
        candidates = [self.sitemap_url]

        if "/learns/" in self.sitemap_url:
            candidates.append(self.sitemap_url.replace("/learns/", "/learn/"))
        elif "/learn/" in self.sitemap_url:
            candidates.append(self.sitemap_url.replace("/learn/", "/learns/"))

        # Deduplicate while preserving order
        unique_candidates: list[str] = []
        for candidate in candidates:
            if candidate not in unique_candidates:
                unique_candidates.append(candidate)

        return unique_candidates

    @staticmethod
    def _strip_namespace(tag: str) -> str:
        """Return XML tag name without namespace prefix."""
        return tag.split("}", 1)[-1] if "}" in tag else tag

    def _parse_sitemap_xml(self, xml_content: str) -> list[PageUrl]:
        """
        Parse sitemap XML and extract PageUrl objects.

        Args:
            xml_content: Raw XML string from sitemap.

        Returns:
            List of PageUrl objects.

        Raises:
            ParseError: If XML is malformed or cannot be parsed.
        """
        try:
            root = ET.fromstring(xml_content)
            urls = []

            for url_elem in root.iter():
                if self._strip_namespace(url_elem.tag) != "url":
                    continue

                loc_elem = None
                changefreq_elem = None
                priority_elem = None

                for child in list(url_elem):
                    child_tag = self._strip_namespace(child.tag)
                    if child_tag == "loc":
                        loc_elem = child
                    elif child_tag == "changefreq":
                        changefreq_elem = child
                    elif child_tag == "priority":
                        priority_elem = child

                if loc_elem is None:
                    continue

                url = loc_elem.text
                if not url or not url.startswith("http"):
                    continue

                # Extract path from URL
                parsed = urlparse(url)
                path = parsed.path

                changefreq = (
                    changefreq_elem.text if changefreq_elem is not None else "weekly"
                )
                try:
                    priority = (
                        float(priority_elem.text) if priority_elem is not None else 0.5
                    )
                except (TypeError, ValueError):
                    priority = 0.5

                urls.append(
                    PageUrl(
                        url=url, path=path, changefreq=changefreq, priority=priority
                    )
                )

            if not urls:
                raise ParseError("No valid URLs found in sitemap XML")

            return urls
        except ET.ParseError as e:
            raise ParseError(f"Failed to parse sitemap XML: {e}") from e
        except Exception as e:
            raise ParseError(f"Unexpected error parsing sitemap: {e}") from e

    def fetch_sitemap(self) -> list[PageUrl]:
        """
        Fetch and parse the sitemap to get all page URLs.

        Returns:
            List of PageUrl objects for all documentation pages.

        Raises:
            NetworkError: If sitemap cannot be fetched.
            ParseError: If sitemap XML is malformed.
        """
        last_exception = None
        delay = self.request_delay
        sitemap_candidates = self._sitemap_candidates()

        for sitemap_idx, sitemap_url in enumerate(sitemap_candidates):
            for attempt in range(self.max_retries + 1):
                try:
                    logger.info(
                        f"Fetching sitemap from {sitemap_url} (attempt {attempt + 1})"
                    )
                    response = requests.get(sitemap_url, timeout=self.timeout)
                    response.raise_for_status()

                    urls = self._parse_sitemap_xml(response.text)
                    if sitemap_url != self.sitemap_url:
                        logger.info(
                            f"Primary sitemap failed. Using fallback sitemap URL: {sitemap_url}"
                        )
                    logger.info(f"Successfully parsed {len(urls)} URLs from sitemap")
                    return urls

                except requests.exceptions.RequestException as e:
                    last_exception = e
                    status_code = (
                        e.response.status_code
                        if hasattr(e, "response") and e.response is not None
                        else None
                    )

                    # When a sitemap URL is missing, try alternate candidate immediately.
                    has_fallback = sitemap_idx < len(sitemap_candidates) - 1
                    if status_code == 404 and has_fallback:
                        logger.warning(
                            f"Sitemap {sitemap_url} returned 404. "
                            "Trying alternate sitemap URL."
                        )
                        break

                    if attempt < self.max_retries:
                        wait_time = delay * (2**attempt)  # Exponential backoff
                        logger.warning(
                            f"Sitemap fetch failed (attempt {attempt + 1}/{self.max_retries + 1}): {e}. "
                            f"Retrying in {wait_time:.2f}s..."
                        )
                        time.sleep(wait_time)
                    else:
                        logger.error(
                            f"Failed to fetch sitemap after {self.max_retries + 1} attempts: {e}"
                        )

                except ParseError as e:
                    last_exception = e
                    has_fallback = sitemap_idx < len(sitemap_candidates) - 1
                    if has_fallback:
                        logger.warning(
                            f"Failed to parse sitemap from {sitemap_url}: {e}. "
                            "Trying alternate sitemap URL."
                        )
                        break

                    logger.error(f"Failed to parse sitemap XML: {e}")
                    raise

        # Should never reach here, but just in case
        if last_exception:
            raise NetworkError(f"Failed to fetch sitemap: {last_exception}") from last_exception

    def _extract_metadata(self, soup: BeautifulSoup) -> ArticleMetadata:
        """
        Extract metadata from HTML using BeautifulSoup.

        Args:
            soup: BeautifulSoup parsed HTML object.

        Returns:
            ArticleMetadata with title, description, and headings.
        """
        # Extract title (priority: h1 > title tag)
        title = ""
        h1 = soup.find("h1")
        if h1:
            title = h1.get_text(strip=True)
        else:
            title_tag = soup.find("title")
            if title_tag:
                title = title_tag.get_text(strip=True)

        # Extract description
        description = ""
        meta_desc = soup.find("meta", {"name": "description"})
        if meta_desc and meta_desc.get("content"):
            description = meta_desc["content"].strip()

        # Extract headings hierarchy
        headings = []
        for heading in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
            text = heading.get_text(strip=True)
            if text:
                headings.append(text)

        return ArticleMetadata(
            title=title or "Untitled", description=description, headings=headings
        )

    def _extract_content(self, soup: BeautifulSoup) -> str:
        """
        Find main content and remove unwanted elements.

        Args:
            soup: BeautifulSoup parsed HTML object.

        Returns:
            Clean text content with HTML removed.

        Raises:
            ParseError: If no extractable content is found.
        """
        # Find main content container (priority order)
        content = None
        if soup.find("article"):
            content = soup.find("article")
        elif soup.find("main"):
            content = soup.find("main")
        elif soup.find("div", class_="theme-doc-markdown"):
            content = soup.find("div", class_="theme-doc-markdown")
        else:
            # Fallback: find div with 'content' in class
            content = soup.find("div", class_=lambda x: x and "content" in x.lower())

        if not content:
            raise ParseError("No extractable content found in HTML")

        # Remove unwanted elements
        for tag in content.find_all(
            ["nav", "header", "footer", "aside", "script", "style", "noscript"]
        ):
            tag.decompose()

        # Remove sidebar and TOC elements
        for tag in content.find_all(
            ["div"],
            class_=lambda x: x
            and any(
                keyword in x.lower()
                for keyword in ["sidebar", "toc", "table-of-contents", "breadcrumb"]
            ),
        ):
            tag.decompose()

        # Extract clean text
        clean_text = content.get_text(separator="\n", strip=True)

        if not clean_text or len(clean_text.strip()) < 10:
            raise ParseError("Extracted content is empty or too short")

        return clean_text

    def parse_html(self, html: str, url: str) -> Article:
        """
        Parse HTML to extract content and metadata using BeautifulSoup.

        Args:
            html: Raw HTML string.
            url: Source URL (for metadata).

        Returns:
            Article with extracted content and metadata.

        Raises:
            ParseError: If content cannot be extracted.
        """
        try:
            soup = BeautifulSoup(html, "lxml")
            metadata = self._extract_metadata(soup)
            content = self._extract_content(soup)

            return Article(
                url=url, metadata=metadata, content=content, fetched_at=datetime.now()
            )
        except Exception as e:
            raise ParseError(f"Failed to parse HTML: {e}") from e

    def fetch_page(self, url: str) -> FetchResult[Article]:
        """
        Fetch a single page and extract article content and metadata.

        Args:
            url: Full URL of the page to fetch.

        Returns:
            FetchResult[Article] with data (content + metadata) or error details.
        """
        try:
            response = requests.get(url, timeout=self.timeout)

            # Store status_code before raise_for_status() in case exception doesn't have response
            status_code = response.status_code
            response.raise_for_status()

            article = self.parse_html(response.text, url)

            return FetchResult[Article](success=True, data=article)

        except requests.exceptions.HTTPError as e:
            error_type, status_code = get_http_error_type(
                e, fallback_status_code=status_code
            )
            logger.warning(f"HTTP error fetching {url}: {e} (status: {status_code})")
            return FetchResult(
                success=False,
                error=FetchError(
                    url=url,
                    error_type=error_type,
                    message=f"HTTP {status_code}: {e}" if status_code else str(e),
                    status_code=status_code,
                ),
            )

        except requests.exceptions.Timeout as e:
            logger.warning(f"Timeout fetching {url}: {e}")
            return FetchResult(
                success=False,
                error=FetchError(
                    url=url,
                    error_type="network",
                    message=f"Request timeout: {e}",
                    status_code=None,
                ),
            )

        except requests.exceptions.RequestException as e:
            logger.warning(f"Network error fetching {url}: {e}")
            return FetchResult(
                success=False,
                error=FetchError(
                    url=url,
                    error_type="network",
                    message=f"Network error: {e}",
                    status_code=None,
                ),
            )

        except ParseError as e:
            logger.warning(f"Parse error for {url}: {e}")
            return FetchResult(
                success=False,
                error=FetchError(
                    url=url,
                    error_type="parse_error",
                    message=f"Failed to parse HTML: {e}",
                    status_code=None,
                ),
            )

        except Exception as e:
            logger.error(f"Unexpected error fetching {url}: {e}")
            return FetchResult(
                success=False,
                error=FetchError(
                    url=url,
                    error_type="network",
                    message=f"Unexpected error: {e}",
                    status_code=None,
                ),
            )

    def fetch_all(
        self,
        urls: list[str] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> BatchFetchResult[Article]:
        """
        Fetch all pages from sitemap (or provided URL list).

        Args:
            urls: Optional list of URLs. If None, fetches sitemap first.
            progress_callback: Optional callback(current, total) for progress.

        Returns:
            BatchFetchResult with all articles and any failures.

        Raises:
            NetworkError: If sitemap fetch fails and urls not provided.
        """
        # Get URLs from sitemap if not provided
        if urls is None:
            page_urls = self.fetch_sitemap()
            urls = [page_url.url for page_url in page_urls]
            logger.info(
                f"No URLs provided. Loaded {len(urls)} URLs from sitemap automatically."
            )

        total = len(urls)
        articles = []
        failures = []

        logger.info(f"Starting batch fetch of {total} pages")

        for idx, url in enumerate(urls):
            result = self.fetch_page(url)

            if result.success and result.data:
                articles.append(result.data)
            elif result.error:
                # Identify transient errors eligible for retry
                is_transient_error = result.error.error_type == "rate_limited"

                if is_transient_error:
                    logger.warning(
                        f"Transient error for {url}, applying exponential backoff"
                    )

                    task_failed = True
                    # Retry with exponential backoff
                    for attempt in range(self.max_retries):
                        # Calculate exponential backoff: base_delay * (2 ^ attempt)
                        wait_time = self.request_delay * (2**attempt)

                        logger.info(
                            f"Retrying {url} (attempt {attempt + 1}/{self.max_retries}) "
                            f"after {wait_time}s delay"
                        )

                        time.sleep(wait_time)
                        result = self.fetch_page(url)

                        if result.success and result.data:
                            articles.append(result.data)
                            task_failed = False
                            logger.info(
                                f"Successfully fetched {url} after {attempt + 1} retries"
                            )
                            break

                    if task_failed:
                        # All retries exhausted
                        logger.error(
                            f"Failed to fetch {url} after {self.max_retries} retries"
                        )
                        failures.append(result.error)
                else:
                    # Non-transient error, fail immediately
                    failures.append(result.error)

            # Progress callback regardless of success/failure
            if progress_callback:
                progress_callback(idx + 1, total)

        success_count = len(articles)
        failure_count = len(failures)

        logger.info(
            f"Batch fetch complete: {success_count} successful, {failure_count} failed out of {total} total"
        )

        return BatchFetchResult[Article](
            items=articles,
            failures=failures,
            total=total,
            success_count=success_count,
            failure_count=failure_count,
        )

    def to_documents(
        self, articles: list[Article], chunk_size: int = 800, chunk_overlap: int = 100
    ) -> list[CustomDocument]:
        """
        Convert articles to CustomDocument instances with hierarchical chunk structure.

        Args:
            articles: List of Article objects with clean text content.
            chunk_size: Maximum characters per chunk.
            chunk_overlap: Overlap between chunks.

        Returns:
            List of CustomDocument instances, one per Article.
            Each Document contains all its chunks accessible via the chunks property.

        Raises:
            ValueError: If articles list is empty or invalid.
            TypeError: If articles contain non-Article objects.
        """
        if not articles:
            raise ValueError("articles list cannot be empty")

        if not isinstance(articles, list):
            raise TypeError("articles must be a list")

        for article in articles:
            if not isinstance(article, Article):
                raise TypeError(
                    f"All articles must be Article instances, got {type(article)}"
                )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        documents = []

        for article in articles:
            try:
                # Create base metadata (US3: Preserve all article metadata)
                metadata = {
                    "source": article.url,
                    "title": article.metadata.title or "Untitled",
                    "description": article.metadata.description or "",
                    "headings": article.metadata.headings or [],
                    "fetched_at": article.fetched_at.isoformat(),
                }

                # Validate required metadata fields (US3)
                required_fields = [
                    "source",
                    "title",
                    "description",
                    "headings",
                    "fetched_at",
                ]
                for field in required_fields:
                    if field not in metadata:
                        raise ValueError(
                            f"Required metadata field '{field}' is missing"
                        )

                # Split content into chunks
                text_chunks = splitter.split_text(article.content)

                # Handle edge case: empty content or zero chunks
                if not text_chunks:
                    # If no chunks produced, create one chunk with the original content
                    # But skip creating chunks if content is empty
                    if article.content:
                        text_chunks = [article.content]
                    else:
                        text_chunks = []  # Empty content = no chunks

                # Create parent Document with UUID4 document_id
                parent_doc = CustomDocument(
                    document_id=None,  # Will be auto-generated as UUID4
                    metadata=metadata.copy(),
                    chunks=[],  # Will be populated with chunk Documents
                    raw_content=article.content,  # Original article content
                    parent_document_id=None,  # Parent has no parent
                )

                # Create chunk Documents
                chunk_documents = []
                for chunk_text in text_chunks:
                    chunk_doc = CustomDocument(
                        document_id=None,  # Will be auto-generated as UUID4
                        metadata=metadata.copy(),  # Inherit article metadata
                        chunks=[],  # Chunks are leaf nodes
                        raw_content=chunk_text,  # Chunk text
                        parent_document_id=parent_doc.document_id,  # Reference to parent
                    )
                    chunk_documents.append(chunk_doc)

                # Add chunks to parent Document
                parent_doc.set_chunks(chunk_documents)


                # Validate chunks list contains only CustomDocument instances (US2)
                for chunk in chunk_documents:
                    if not isinstance(chunk, CustomDocument):
                        raise TypeError(
                            f"All chunks must be CustomDocument instances, got {type(chunk)}"
                        )
                    # Validate chunk parent_document_id references valid parent (US2)
                    if chunk.parent_document_id != parent_doc.document_id:
                        raise ValueError(
                            f"Chunk parent_document_id {chunk.parent_document_id} "
                            f"does not match parent document_id {parent_doc.document_id}"
                        )

                documents.append(parent_doc)

                logger.debug(
                    f"Chunk access validation passed for article {article.url}: "
                    f"{len(chunk_documents)} chunks with valid parent references"
                )

                logger.debug(
                    f"Created Document for article {article.url}: "
                    f"id={parent_doc.document_id}, chunks={len(chunk_documents)}"
                )
                logger.debug(
                    f"Metadata preserved for article {article.url}: "
                    f"source={metadata['source']}, title={metadata['title']}, "
                    f"chunks={len(chunk_documents)} chunks with inherited metadata"
                )

            except Exception as e:
                logger.error(f"Error creating Document for article {article.url}: {e}")
                raise

        logger.info(
            f"Created {len(documents)} Documents from {len(articles)} articles "
            f"(total chunks: {sum(len(doc.chunks) for doc in documents)})"
        )
        return documents


if __name__ == "__main__":
    manager = LearningResourceManager()
    page_urls = manager.fetch_sitemap()
    print(page_urls)
    urls = [page_url.url for page_url in page_urls]
    articles = manager.fetch_all(urls=urls[:10])
    print(articles)
    articles = articles.items
    documents = manager.to_documents(articles)
    print(documents)
