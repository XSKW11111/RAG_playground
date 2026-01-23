"""
Common Fetch Models

Reusable data classes for fetch operations across resource managers.
Extracted from LearningResourceManager for project-wide reuse.
"""

from dataclasses import dataclass
from typing import TypeVar, Generic

# ============================================================================
# Type Variables
# ============================================================================

T = TypeVar('T')
"""Generic type parameter for fetch result data types."""


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class FetchError:
    """
    Represents error details for any failed fetch operation.
    
    This class is already generic enough to be reused across all resource
    managers without modification.
    
    Attributes:
        url: URL that failed to fetch
        error_type: Category of error ("network", "not_found", "rate_limited", "parse_error")
        message: Human-readable error description
        status_code: HTTP status code (if applicable, None for non-HTTP errors)
    """
    url: str
    error_type: str  # "network" | "not_found" | "rate_limited" | "parse_error"
    message: str
    status_code: int | None = None


@dataclass
class FetchResult(Generic[T]):
    """
    Represents the outcome of a single fetch operation.
    
    Generic result wrapper that can hold any data type while maintaining
    type safety through TypeVar.
    
    Type Parameters:
        T: The type of data being fetched (e.g., Article, Pokemon, etc.)
    
    Attributes:
        success: Whether fetch succeeded
        data: Fetched data (generic type T) - present if success=True
        error: Error details - present if success=False
    
    Example:
        >>> result: FetchResult[Article] = FetchResult(
        ...     success=True,
        ...     data=article,
        ...     error=None
        ... )
    """
    success: bool
    data: T | None = None
    error: FetchError | None = None


@dataclass
class BatchFetchResult(Generic[T]):
    """
    Represents the outcome of a batch fetch operation.
    
    Generic batch result wrapper that can hold any list of items while
    maintaining type safety through TypeVar.
    
    Type Parameters:
        T: The type of items being fetched (e.g., Article, Pokemon, etc.)
    
    Attributes:
        items: Successfully fetched items (generic type T)
        failures: Failed fetches with error details
        total: Total items attempted
        success_count: Number of successful fetches
        failure_count: Number of failed fetches
    
    Validation:
        - total == success_count + failure_count
        - len(items) == success_count
        - len(failures) == failure_count
    
    Example:
        >>> result: BatchFetchResult[Article] = BatchFetchResult(
        ...     items=[article1, article2],
        ...     failures=[error1],
        ...     total=3,
        ...     success_count=2,
        ...     failure_count=1
        ... )
    """
    items: list[T]
    failures: list[FetchError]
    total: int
    success_count: int
    failure_count: int
