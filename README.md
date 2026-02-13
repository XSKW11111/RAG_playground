# RAG Playground

A flexible Retrieval-Augmented Generation (RAG) system built with Python, Flask, FAISS, and OpenAI embeddings. This project provides a complete pipeline for embedding documents, building vector indexes, and querying them via a REST API.

## Features

- **Document Embedding**: Convert text documents into vector embeddings using OpenAI's embedding models
- **Vector Search**: Fast similarity search using FAISS (Facebook AI Similarity Search)
- **REST API**: Query the RAG system via a Flask-based HTTP API
- **Effect House Learn Crawler**: Fetch and index all docs pages directly from sitemap
- **Hierarchical Documents**: CustomDocument class supports parent-chunk document structures
- **Configurable**: Centralized configuration via environment variables
- **Logging**: Comprehensive logging throughout the application
- **Input Validation**: Robust validation for API requests
- **Modular Design**: Clean separation of concerns with service modules

## Architecture

```
RAG_Playground/
├── models/                  # Data models
│   ├── __init__.py
│   └── document.py          # CustomDocument class (hierarchical document structure)
├── service/
│   ├── embedding/           # Embedding model implementations
│   │   ├── __init__.py
│   │   └── embedding.py     # OpenAI embedding model
│   └── resource_manager/    # Resource management utilities
│       ├── __init__.py
│       ├── learning_resource_manager.py  # Learning resource manager with document chunking
│       └── pokemon_resource_manager.py
├── utils/
│   ├── __init__.py
│   ├── logger.py            # Logging utilities
│   └── util.py              # Helper functions
├── docs/                    # Document storage
├── embeddings/              # Cached embeddings (auto-generated)
├── config.py                # Centralized configuration
├── rag.py                   # RAG core functionality
├── server.py                # Flask API server
└── requirements.txt         # Python dependencies
```

## Prerequisites

- Python 3.10 or higher
- OpenAI API key

## Installation

1. **Clone the repository**:

   ```bash
   git clone <repository-url>
   cd RAG_Playground
   ```

2. **Create a virtual environment and install dependencies**:

   ```bash
   uv sync
   ```

   This will automatically:
   - Create a virtual environment (`.venv`)
   - Install all dependencies from `pyproject.toml`

   To activate the virtual environment (optional, since `uv run` handles this automatically):

   ```bash
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

4. **Set up environment variables**:

   Create a `.env` file in the project root:

   ```bash
   # WARNING: Replace this with your own API key
   # This is a sample - never commit real API keys to version control
   OPENAI_API_KEY=your_api_key_here

   # Optional configuration (defaults shown)
   OPENAI_MODEL=text-embedding-3-small
   EMBEDDING_DIMENSIONS=768
   CHUNK_SIZE=800

   # Flask configuration
   FLASK_DEBUG=false
   FLASK_HOST=127.0.0.1
   FLASK_PORT=5000

   # Query configuration
   DEFAULT_TOP_K=5
   MAX_TOP_K=20
   MAX_QUERY_LENGTH=2000

   # Logging
   LOG_LEVEL=INFO
   ```

## Usage

### Building the Index

#### Effect House Learn (default mode)

Build from all pages listed in the sitemap:

   ```bash
   uv run python rag.py
   ```

   Or if the virtual environment is activated:

   ```bash
   python rag.py
   ```

   This will:
   - Fetch all URLs from `https://effecthouse.tiktok.com/learn/sitemap.xml`
   - Download and parse HTML pages under `/learn/`
   - Chunk, embed, and index content into `index.faiss`
   - Save retrieval metadata to `index_metadata.json`

#### Legacy local-file mode

To build from a local text file instead of sitemap crawling:

```bash
python rag.py --input-path ./docs/your_file.txt
```

#### Useful options

```bash
# Limit crawl size while testing
python rag.py --max-pages 50

# Build + run a query
python rag.py --query "How do I start with Effect House?" --top-k 5
```

### Starting the API Server

```bash
uv run python server.py
```

Or if the virtual environment is activated:

```bash
python server.py
```

The server will start on `http://127.0.0.1:5000` by default.

### Querying via API

**Endpoint**: `POST /query`

**Request**:

```json
{
  "query": "Your search query here",
  "k": 5 // Optional: number of results (default: 5, max: 20)
}
```

**Example with curl**:

```bash
curl -X POST http://127.0.0.1:5000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the main topic?", "k": 3}'
```

**Example with Python**:

```python
import requests

response = requests.post(
    "http://127.0.0.1:5000/query",
    json={"query": "What is the main topic?", "k": 3}
)

print(response.json())
```

### Working with CustomDocument

The `CustomDocument` class provides a hierarchical document structure where parent Documents contain chunk Documents:

```python
from service.resource_manager.learning_resource_manager import LearningResourceManager
from models.document import CustomDocument

# Initialize manager
manager = LearningResourceManager()

# Fetch articles and convert to Documents
articles = manager.fetch_all(urls=url_list)
documents = manager.to_documents(articles.items)

# Each document represents one article with all its chunks
document = documents[0]

# Access document properties
print(f"Document ID: {document.document_id}")
print(f"Title: {document.metadata['title']}")
print(f"Content length: {len(document.raw_content)}")

# Access chunks (each chunk is also a CustomDocument)
for chunk in document.chunks:
    print(f"Chunk ID: {chunk.document_id}")
    print(f"Parent ID: {chunk.parent_document_id}")
    print(f"Chunk content: {chunk.raw_content[:100]}...")

# Convert to LangChain Document for compatibility
langchain_doc = document.to_langchain_document()
```

**Response**:

```json
{
  "response": [
    {
      "distance": 0.234,
      "index": 42
    },
    {
      "distance": 0.312,
      "index": 17
    },
    {
      "distance": 0.398,
      "index": 8
    }
  ]
}
```

## Configuration

All configuration is managed in `config.py` and can be overridden with environment variables:

| Variable               | Default                  | Description                      |
| ---------------------- | ------------------------ | -------------------------------- |
| `OPENAI_API_KEY`       | _required_               | Your OpenAI API key              |
| `OPENAI_MODEL`         | `text-embedding-3-small` | OpenAI embedding model           |
| `EMBEDDING_DIMENSIONS` | `768`                    | Embedding vector dimensions      |
| `CHUNK_SIZE`           | `800`                    | Text chunk size for processing   |
| `CHUNK_OVERLAP`        | `100`                    | Text overlap between chunks      |
| `EFFECTHOUSE_SITEMAP_URL` | `https://effecthouse.tiktok.com/learn/sitemap.xml` | Sitemap used for crawling |
| `FETCH_REQUEST_DELAY`  | `0.5`                    | Delay between crawl requests (s) |
| `FETCH_TIMEOUT`        | `30`                     | Crawl request timeout (s)        |
| `FETCH_MAX_RETRIES`    | `3`                      | Max retries for fetch failures   |
| `RAG_DATASET_NAME`     | `effecthouse_learn`      | Embedding cache subdirectory     |
| `RAG_METADATA_FILE`    | `index_metadata.json`    | Retrieval metadata output file   |
| `FLASK_DEBUG`          | `false`                  | Enable Flask debug mode          |
| `FLASK_HOST`           | `127.0.0.1`              | Flask server host                |
| `FLASK_PORT`           | `5000`                   | Flask server port                |
| `DEFAULT_TOP_K`        | `5`                      | Default number of search results |
| `MAX_TOP_K`            | `20`                     | Maximum allowed search results   |
| `MAX_QUERY_LENGTH`     | `2000`                   | Maximum query string length      |
| `LOG_LEVEL`            | `INFO`                   | Logging level                    |

### Validate Configuration

```bash
uv run python config.py
```

Or if the virtual environment is activated:

```bash
python config.py
```

This will validate your configuration and print a summary.

## Development

### Project Structure

- **`service/embedding/embedding.py`**: Handles document embedding using OpenAI's API
- **`rag.py`**: Core RAG functionality (indexing, querying)
- **`server.py`**: Flask API server with request validation
- **`config.py`**: Centralized configuration management
- **`utils/logger.py`**: Logging utilities
- **`utils/util.py`**: Helper functions

### Running Tests

```bash
# Run all tests
uv run pytest

# Run with coverage
uv run pytest --cov=. --cov-report=html

# Run specific test file
uv run pytest tests/test_embedding.py
```

Or if the virtual environment is activated:

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=. --cov-report=html

# Run specific test file
pytest tests/test_embedding.py
```

### Code Quality

The codebase follows these best practices:

- Type hints for function signatures
- Comprehensive docstrings
- Input validation at API boundaries
- Centralized configuration
- Structured logging
- Error handling with meaningful messages

## Security Considerations

1. **API Key Management**: Never commit API keys to version control. Use environment variables or secure secret management.

2. **Production Deployment**:
   - Set `FLASK_DEBUG=false` in production
   - Use a production WSGI server (e.g., Gunicorn, uWSGI)
   - Implement rate limiting
   - Add authentication/authorization

3. **Input Validation**: The API includes validation for query length, type, and format.

## Troubleshooting

### Common Issues

**Import Errors**:

- Ensure all `__init__.py` files are present in package directories
- Verify virtual environment is activated

**API Key Errors**:

- Check `.env` file contains valid `OPENAI_API_KEY`
- Run `python config.py` to validate configuration

**FAISS Index Not Found**:

- Run `uv run python rag.py` to build the index first
- Check that `index.faiss` exists in project root

**Empty Results**:

- Verify documents exist in `docs/` directory
- Rebuild index with `uv run python rag.py`
- Check embedding dimensions match between indexing and querying

## Performance Optimization

- **Embeddings Caching**: Embeddings are cached in `embeddings/` to avoid regenerating
- **FAISS Index Type**: Uses HNSW (Hierarchical Navigable Small World) for fast approximate search
- **Chunk Size**: Adjust `CHUNK_SIZE` based on your document characteristics

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]

## Support

For issues and questions:

1. Check the Troubleshooting section
2. Review configuration with `uv run python config.py`
3. Check logs for detailed error messages
4. Open an issue on GitHub

## Acknowledgments

- [OpenAI](https://openai.com/) for embedding models
- [FAISS](https://github.com/facebookresearch/faiss) for vector similarity search
- [Flask](https://flask.palletsprojects.com/) for the web framework
