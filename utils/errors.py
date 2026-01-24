class LearningResourceError(Exception):
    """Base exception for learning resource manager errors."""

    pass


class NetworkError(Exception):
    """Raised when a network operation fails."""

    pass


class ParseError(Exception):
    """Raised when HTML or XML parsing fails."""

    pass
