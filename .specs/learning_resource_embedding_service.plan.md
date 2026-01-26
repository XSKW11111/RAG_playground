# Implementation Plan: Learning Resource Embedding Service

## Overview

This plan details the implementation steps for the Learning Resource Embedding Service as defined in the specification. The implementation adds a `build_learning_resource_index()` method to the existing `RAG` class that orchestrates fetching, processing, embedding, and indexing of learning resources.

## Implementation Summary

| Step | Description | File | Estimated LoC |
|------|-------------|------|---------------|
| 1 | Add imports and type hints | `rag.py` | ~10 |
| 2 | Add new instance variables to `__init__` | `rag.py` | ~8 |
| 3 | Implement `build_learning_resource_index()` | `rag.py` | ~80 |
| 4 | Implement `query_learning_resources()` | `rag.py` | ~30 |
| 5 | Write unit tests | `tests/test_rag.py` | ~200 |
| **Total** | | | **~328** |

---

## Step 1: Add Imports and Type Hints

**File**: `rag.py`

**Location**: Lines 1-9 (after existing imports)

**Changes**:
```python
# Add to existing imports
from typing import Callable

# Add new imports for learning resource support
from service.resource_manager.learning_resource_manager import LearningResourceManager
from models.document import CustomDocument
from utils.fetch_models import FetchError
from utils.errors import NetworkError
```

**Rationale**:
- `Callable` needed for `progress_callback` type hint
- `LearningResourceManager` for fetching and processing articles
- `CustomDocument` for the document/chunk data structure
- `FetchError` for the return type (failures list)
- `NetworkError` for exception handling when sitemap fetch fails

---

## Step 2: Add New Instance Variables to `__init__`

**File**: `rag.py`

**Location**: Lines 13-17 (inside `__init__` method)

**Current code**:
```python
def __init__(self, embedding_model: EmbeddingModel, index_path):
    self.embedding_model = embedding_model
    self.index_path = index_path
    self.index = None
```

**New code**:
```python
def __init__(self, embedding_model: EmbeddingModel, index_path):
    self.embedding_model = embedding_model
    self.index_path = index_path
    self.index = None

    # Learning resource support
    self.chunk_index_map: dict[int, str] = {}  # FAISS index -> chunk document_id
    self.chunks_store: dict[str, CustomDocument] = {}  # document_id -> chunk
    self.parent_store: dict[str, CustomDocument] = {}  # document_id -> parent
    self.learning_resource_manager: LearningResourceManager | None = None
```

**Rationale**:
- `chunk_index_map`: Maps FAISS vector index to chunk document ID for retrieval
- `chunks_store`: Stores chunk documents by ID for content retrieval
- `parent_store`: Stores parent documents by ID for context retrieval
- `learning_resource_manager`: Lazy-initialized manager instance

---

## Step 3: Implement `build_learning_resource_index()`

**File**: `rag.py`

**Location**: After `embed_text()` method (around line 88)

**Implementation**:

```python
def build_learning_resource_index(
    self,
    urls: list[str] | None = None,
    save_embeddings_path: str = "learning_resource_embeddings.npy",
    chunk_size: int | None = None,
    chunk_overlap: int = 100,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> dict:
    """
    Build FAISS index from learning resources (Effect House documentation).

    This method orchestrates the complete pipeline:
    1. Fetch articles using LearningResourceManager
    2. Convert to chunked CustomDocuments
    3. Generate embeddings for each chunk
    4. Build FAISS index
    5. Store chunk metadata for retrieval

    Args:
        urls: URLs to fetch. If None, fetches sitemap first.
        save_embeddings_path: Cache filename for embeddings (stored under EMBEDDINGS_DIR/learning_resource/).
        chunk_size: Max characters per chunk (default: config.CHUNK_SIZE).
        chunk_overlap: Overlap between chunks (default: 100).
        progress_callback: Optional callback(stage, current, total) for progress updates.
            Stages: "fetch", "convert", "embed", "index", "complete"

    Returns:
        Dict with:
            - total_documents: Number of parent documents processed
            - total_chunks: Total chunks created
            - total_vectors: Vectors added to FAISS index
            - failures: List of FetchError for failed fetches
            - embeddings_cached: Whether embeddings were loaded from cache

    Raises:
        ValueError: If no articles could be fetched.
        NetworkError: If sitemap fetch fails (when urls is None).
    """
    chunk_size = chunk_size if chunk_size is not None else config.CHUNK_SIZE

    logger.info("Starting learning resource index build")

    # Initialize manager if needed
    if self.learning_resource_manager is None:
        self.learning_resource_manager = LearningResourceManager()

    # Stage 1: Fetch articles
    logger.info("Stage 1: Fetching articles")
    if progress_callback:
        progress_callback("fetch", 0, 1)

    if urls is None:
        logger.info("No URLs provided, fetching from sitemap")
        page_urls = self.learning_resource_manager.fetch_sitemap()
        urls = [pu.url for pu in page_urls]
        logger.info(f"Found {len(urls)} URLs in sitemap")

    batch_result = self.learning_resource_manager.fetch_all(urls=urls)

    if progress_callback:
        progress_callback("fetch", 1, 1)

    if not batch_result.items:
        raise ValueError(f"No articles could be fetched. Failures: {len(batch_result.failures)}")

    logger.info(f"Fetched {batch_result.success_count} articles, {batch_result.failure_count} failures")

    # Stage 2: Convert to documents with chunks
    logger.info("Stage 2: Converting articles to documents")
    if progress_callback:
        progress_callback("convert", 0, len(batch_result.items))

    documents = self.learning_resource_manager.to_documents(
        batch_result.items,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    if progress_callback:
        progress_callback("convert", len(batch_result.items), len(batch_result.items))

    # Collect all chunks and populate stores
    all_chunks: list[CustomDocument] = []
    self.parent_store.clear()
    self.chunks_store.clear()
    self.chunk_index_map.clear()

    for doc in documents:
        self.parent_store[doc.document_id] = doc
        for chunk in doc.chunks:
            all_chunks.append(chunk)
            self.chunks_store[chunk.document_id] = chunk

    logger.info(f"Created {len(documents)} documents with {len(all_chunks)} total chunks")

    # Stage 3: Generate embeddings (with caching)
    logger.info("Stage 3: Generating embeddings")
    embeddings_full_path = config.EMBEDDINGS_DIR / "learning_resource" / save_embeddings_path
    embeddings = np.array([])
    embeddings_cached = False

    try:
        embeddings = self.embedding_model.load_embeddings(str(embeddings_full_path))
        if len(embeddings) == len(all_chunks):
            embeddings_cached = True
            logger.info(f"Loaded {len(embeddings)} embeddings from cache: {embeddings_full_path}")
        else:
            logger.warning(
                f"Cache size mismatch (cached: {len(embeddings)}, needed: {len(all_chunks)}), "
                "regenerating embeddings"
            )
            embeddings = np.array([])
    except (FileNotFoundError, IOError) as e:
        logger.info(f"No cached embeddings found: {e}")

    if embeddings.size == 0:
        logger.info(f"Generating embeddings for {len(all_chunks)} chunks")
        embeddings_list = []
        for i, chunk in enumerate(all_chunks):
            if progress_callback:
                progress_callback("embed", i + 1, len(all_chunks))
            embedding = self.embedding_model.embed(chunk.raw_content)
            embeddings_list.append(embedding)
            if (i + 1) % 50 == 0:
                logger.debug(f"Embedded {i + 1}/{len(all_chunks)} chunks")
        embeddings = np.array(embeddings_list, dtype=np.float32)

        # Save to cache
        try:
            self.embedding_model.save_embeddings(embeddings, str(embeddings_full_path))
            logger.info(f"Saved embeddings to cache: {embeddings_full_path}")
        except (IOError, OSError) as e:
            logger.warning(f"Failed to save embeddings to cache: {e}")

    # Stage 4: Build FAISS index
    logger.info("Stage 4: Building FAISS index")
    if progress_callback:
        progress_callback("index", 0, 1)

    dim = embeddings[0].shape[0]
    self.index = faiss.IndexHNSWFlat(dim, config.FAISS_HNSW_M)

    # Ensure float32 dtype for FAISS compatibility
    if embeddings.dtype != np.float32:
        embeddings = embeddings.astype(np.float32)

    for i, (embedding, chunk) in enumerate(zip(embeddings, all_chunks)):
        self.index.add(embedding.reshape(1, -1))
        self.chunk_index_map[i] = chunk.document_id

    if progress_callback:
        progress_callback("index", 1, 1)

    logger.info(f"Index built successfully with {self.index.ntotal} vectors")

    # Complete
    if progress_callback:
        progress_callback("complete", 1, 1)

    result = {
        "total_documents": len(documents),
        "total_chunks": len(all_chunks),
        "total_vectors": self.index.ntotal,
        "failures": batch_result.failures,
        "embeddings_cached": embeddings_cached,
    }

    logger.info(
        f"Learning resource index build complete: "
        f"{result['total_documents']} documents, "
        f"{result['total_chunks']} chunks, "
        f"{result['total_vectors']} vectors"
    )

    return result
```

**Key Implementation Details**:

1. **Lazy initialization**: `learning_resource_manager` created on first use
2. **URL resolution**: If `urls` is None, fetches sitemap first
3. **Store management**: Clears stores before populating to support re-indexing
4. **Caching validation**: Checks cache size matches chunk count
5. **Progress reporting**: Calls callback at each stage with (stage, current, total)
6. **Error handling**: ValueError if no articles fetched, passes through NetworkError from sitemap
7. **FAISS dtype requirement**: Embeddings must be `float32` for FAISS compatibility - explicitly set dtype when creating array

---

## Step 4: Implement `query_learning_resources()`

**File**: `rag.py`

**Location**: After `query()` method (around line 120)

**Implementation**:

```python
def query_learning_resources(self, query_text: str, k: int = 5) -> list[dict]:
    """
    Query learning resources and return enriched results with chunk content and metadata.

    Args:
        query_text: The query string to search for.
        k: Number of top results to return (default: 5).

    Returns:
        List of dicts, each containing:
            - distance: float - similarity distance
            - chunk_id: str - chunk document ID
            - chunk_content: str - the chunk text content
            - parent_id: str - parent document ID
            - title: str - article title from metadata
            - source: str - source URL from metadata

    Raises:
        ValueError: If index was not built with build_learning_resource_index().
    """
    if not self.chunk_index_map:
        raise ValueError(
            "No chunk index mapping found. "
            "Build index with build_learning_resource_index() first."
        )

    base_results = self.query(query_text, k)

    enriched_results = []
    for result in base_results:
        idx = result["index"]
        chunk_id = self.chunk_index_map.get(idx)

        if chunk_id is None:
            logger.warning(f"No chunk mapping found for index {idx}")
            continue

        chunk = self.chunks_store.get(chunk_id)
        if chunk is None:
            logger.warning(f"No chunk found for id {chunk_id}")
            continue

        enriched_results.append({
            "distance": result["distance"],
            "chunk_id": chunk_id,
            "chunk_content": chunk.raw_content,
            "parent_id": chunk.parent_document_id,
            "title": chunk.metadata.get("title", ""),
            "source": chunk.metadata.get("source", ""),
        })

    return enriched_results
```

**Key Implementation Details**:

1. **Validation**: Raises ValueError if `chunk_index_map` is empty (not built with learning resources)
2. **Reuses existing query**: Leverages `self.query()` for FAISS search
3. **Graceful handling**: Logs warnings but continues if mapping/chunk not found
4. **Rich metadata**: Returns chunk content plus parent context (title, source URL)

---

## Step 5: Write Unit Tests

**File**: `tests/test_rag.py`

**Location**: Add new test class after existing `TestRAG` class

**Tests to implement**:

### 5.1 Test Class Setup

```python
class TestRAGLearningResources(unittest.TestCase):
    """Test the RAG class learning resource functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
```

### 5.2 Test: Successful Pipeline Execution

```python
@patch('rag.LearningResourceManager')
@patch('rag.config')
@patch('service.embedding.embedding.OpenAI')
@patch('service.embedding.embedding.config')
def test_build_learning_resource_index_success(
    self, mock_embed_config, mock_openai, mock_rag_config, mock_manager_class
):
    """Test successful learning resource index build."""
    # Setup mocks...
    # Verify all stages complete
    # Verify return statistics
```

### 5.3 Test: Embedding Caching

```python
@patch('rag.LearningResourceManager')
@patch('rag.config')
@patch('service.embedding.embedding.OpenAI')
@patch('service.embedding.embedding.config')
def test_build_learning_resource_index_uses_cache(
    self, mock_embed_config, mock_openai, mock_rag_config, mock_manager_class
):
    """Test that embeddings are loaded from cache when available."""
    # First call generates embeddings
    # Second call should load from cache
    # Verify embeddings_cached=True in result
```

### 5.4 Test: Cache Size Mismatch

```python
def test_build_learning_resource_index_cache_mismatch_regenerates(self, ...):
    """Test that cache size mismatch triggers regeneration."""
    # Mock load_embeddings to return wrong size array
    # Verify new embeddings are generated
    # Verify embeddings_cached=False in result
```

### 5.5 Test: Partial Fetch Failures

```python
def test_build_learning_resource_index_partial_failures(self, ...):
    """Test pipeline continues with partial fetch failures."""
    # Mock batch_result with some failures
    # Verify pipeline completes
    # Verify failures in result
```

### 5.6 Test: All Fetches Fail

```python
def test_build_learning_resource_index_all_failures_raises(self, ...):
    """Test ValueError raised when no articles fetched."""
    # Mock batch_result with empty items
    # Verify ValueError is raised
```

### 5.7 Test: Progress Callback

```python
def test_build_learning_resource_index_progress_callback(self, ...):
    """Test progress callback is called for each stage."""
    # Create mock callback
    # Verify callback called with correct stages
    # Verify (current, total) values
```

### 5.8 Test: Query Learning Resources Success

```python
def test_query_learning_resources_success(self, ...):
    """Test querying returns enriched results."""
    # Build index with test documents
    # Query returns correct chunk content
    # Verify metadata (title, source) present
```

### 5.9 Test: Query Learning Resources Without Index

```python
def test_query_learning_resources_without_index_raises(self, ...):
    """Test ValueError raised when index not built."""
    # Create RAG without building learning resource index
    # Verify ValueError raised on query_learning_resources()
```

### 5.10 Test: Instance Variables Initialized

```python
def test_init_learning_resource_variables(self, ...):
    """Test new instance variables are initialized."""
    # Verify chunk_index_map is empty dict
    # Verify chunks_store is empty dict
    # Verify parent_store is empty dict
    # Verify learning_resource_manager is None
```

### 5.11 Test: Sitemap Fetch When No URLs Provided

```python
def test_build_learning_resource_index_fetches_sitemap(self, ...):
    """Test sitemap is fetched when urls=None."""
    # Don't provide urls parameter
    # Verify fetch_sitemap() was called
    # Verify fetch_all() received sitemap URLs
```

---

## Implementation Order

1. **Step 1**: Add imports (no risk, just additions)
2. **Step 2**: Add instance variables to `__init__` (low risk, additive)
3. **Step 3**: Implement `build_learning_resource_index()` (main implementation)
4. **Step 4**: Implement `query_learning_resources()` (depends on Step 3)
5. **Step 5**: Write tests (verify implementation)

---

## Verification Checklist

After implementation, verify:

- [ ] All existing tests pass (`pytest tests/test_rag.py`)
- [ ] New tests pass
- [ ] `build_learning_resource_index()` returns correct statistics
- [ ] Embedding caching works (verify with two consecutive runs)
- [ ] `query_learning_resources()` returns enriched results
- [ ] Progress callback is invoked with correct values
- [ ] Fetch failures are captured but don't abort pipeline
- [ ] ValueError raised when no articles fetched

---

## Risk Assessment

| Risk | Mitigation |
|------|------------|
| Breaking existing functionality | All changes are additive; existing methods unchanged |
| OpenAI API rate limits | Embedding caching reduces API calls on re-runs |
| Large sitemap causing memory issues | Progress callback allows monitoring; can be interrupted |
| Test flakiness with mocks | Use consistent mock setup; verify mock call counts |

---

## Dependencies

No new dependencies required. All imports are from existing modules:
- `service.resource_manager.learning_resource_manager`
- `models.document`
- `utils.fetch_models`
- `utils.errors`
