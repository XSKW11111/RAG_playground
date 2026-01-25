"""
Article data models for Learning Resource Manager.

This module contains data classes used to represent documentation pages
and their metadata.
"""

from dataclasses import dataclass
from datetime import datetime


@dataclass
class PageUrl:
    """Represents a single URL entry from the sitemap."""

    url: str
    path: str
    changefreq: str = "weekly"
    priority: float = 0.5


@dataclass
class ArticleMetadata:
    """Represents metadata extracted from HTML."""

    title: str  # From <title> or <h1>
    description: str  # From <meta name="description">
    headings: list[str]  # Section headings (h1, h2, h3)


@dataclass
class Article:
    """Represents extracted content from a documentation page."""

    url: str
    metadata: ArticleMetadata
    content: str  # Clean text (HTML tags removed)
    fetched_at: datetime
