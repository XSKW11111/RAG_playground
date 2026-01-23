from pathlib import Path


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
