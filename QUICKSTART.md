# Quick Start Guide

Get your RAG Playground up and running in 5 minutes!

## 1. Setup Environment

```bash
# Clone and enter the project
cd RAG_Playground

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 2. Configure API Key

Edit `.env` file and add your OpenAI API key:

```bash
OPENAI_API_KEY=your_actual_api_key_here
```

**Important**: The current API key in `.env` is exposed and should be rotated.

## 3. Build the Index

```bash
# Build FAISS index from all Effect House Learn sitemap pages
python rag.py
```

This will:
- Fetch URLs from `https://effecthouse.tiktok.com/learn/sitemap.xml`
- Download and parse HTML pages under `/learn/`
- Generate embeddings (cached in `embeddings/`)
- Create `index.faiss` and `index_metadata.json`

Legacy local-file mode:

```bash
python rag.py --input-path ./docs/your_file.txt
```

## 4. Start the Server

```bash
python server.py
```

Server will start at `http://127.0.0.1:5000`

## 5. Query the API

```bash
# Using curl
curl -X POST http://127.0.0.1:5000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is TikTok?", "k": 3}'
```

Or using Python:

```python
import requests

response = requests.post(
    "http://127.0.0.1:5000/query",
    json={"query": "What is TikTok?", "k": 3}
)

print(response.json())
```

## Expected Response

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

## Troubleshooting

### Configuration Error
```bash
python config.py  # Validate your configuration
```

### Tests Not Running
```bash
pip install pytest pytest-cov
python -m pytest -v
```

### Import Errors
```bash
# Make sure virtual environment is activated
source .venv/bin/activate
```

## Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Check [CHANGES.md](CHANGES.md) for recent improvements
- Run tests: `python -m pytest`
- Customize configuration in `.env` file

## Common Configuration Options

Add these to your `.env` file:

```bash
# Embedding model
OPENAI_MODEL=text-embedding-3-small
EMBEDDING_DIMENSIONS=768

# Text processing
CHUNK_SIZE=800

# Server settings
FLASK_HOST=127.0.0.1
FLASK_PORT=5000
FLASK_DEBUG=false

# Query settings
DEFAULT_TOP_K=5
MAX_TOP_K=20
MAX_QUERY_LENGTH=2000

# Logging
LOG_LEVEL=INFO
```

## Project Structure

```
RAG_Playground/
├── docs/              # Your documents go here
├── embeddings/        # Cached embeddings (auto-generated)
├── tests/             # Test suite
├── service/           # Core services
│   └── embedding/     # Embedding models
├── utils/             # Utilities (logging, etc.)
├── config.py          # Configuration management
├── rag.py             # RAG implementation
├── server.py          # Flask API server
└── index.faiss        # FAISS index (auto-generated)
```

Happy querying!
