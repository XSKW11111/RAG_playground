from pathlib import Path
import requests


def get_http_error_type(
    error: requests.exceptions.HTTPError, fallback_status_code: int | None = None
) -> tuple[str, int | None]:
    """
    Determine error type and status code from an HTTPError exception.

    Args:
        error: HTTPError exception from requests
        fallback_status_code: Optional status code to use if exception doesn't have response

    Returns:
        Tuple of (error_type, status_code) where:
        - error_type: "not_found" (404), "rate_limited" (429), or "network" (other)
        - status_code: HTTP status code or None if unavailable
    """
    # Try to get status_code from exception response
    if hasattr(error, "response") and error.response is not None:
        status_code = error.response.status_code
    else:
        # Use fallback if provided
        status_code = fallback_status_code

    # Determine error type based on status code
    if status_code == 404:
        error_type = "not_found"
    elif status_code == 429:
        error_type = "rate_limited"
    else:
        error_type = "network"

    return (error_type, status_code)


def read_text_file(file_path):
    """
    Read a text file and return its contents.

    Args:
        file_path: Path to the file (string or Path object)

    Returns:
        The text content as a string

    Raises:
        ValueError: If the file format is not supported
        IOError: If the file cannot be read
    """
    path = Path(file_path)

    # Check if file extension is supported
    if path.suffix.lower() not in [".txt", ".md"]:
        raise ValueError(
            f"Unsupported file format: {path.suffix}. Only .txt and .md files are supported."
        )

    # Read and return file contents
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        raise IOError(f"Failed to read file {file_path}: {str(e)}")
