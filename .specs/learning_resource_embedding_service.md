# Specification: Learning Resource Embedding Service

## Overview

Create a service function for learning resources that orchestrates the complete pipeline from file processing to vector database insertion. This service will be called from `rag.py` to handle the end-to-end workflow of: fetching/processing files using `LearningResourceManager`, generating embeddings using `OpenAIEmbeddingModel`, and inserting data into the FAISS vector database.

## Background & Context

### Existing Architecture

The codebase follows these established patterns:

1. **Embedding Service** (`service/embedding/embedding.py`):
   - `EmbeddingModel` abstract base class with `embed(text: str) -> list[float]`
   - `OpenAIEmbeddingModel` implementation that accepts text strings only
   - Supports `save_embeddings()` and `load_embeddings()` for caching

2. **Learning Resource Manager** (`service/resource_manager/learning_resource_manager.py`):
   - `fetch_sitemap() -> list[PageUrl]` - Fetches sitemap URLs
   - `fetch_page(url: str) -> FetchResult[Article]` - Single page fetch
   - `fetch_all(urls: list[str]) -> BatchFetchResult[Article]` - Batch fetch
   - `to_documents(articles: list[Article]) -> list[CustomDocument]` - Converts to hierarchical documents with chunks

3. **RAG Class** (`rag.py`):
   - Current implementation handles simple text files with `build_index(input_path)`
   - Uses FAISS `IndexHNSWFlat` for vector storage
   - Supports embedding caching via `.npy` files

4. **CustomDocument** (`models/document.py`):
   - Hierarchical structure: parent documents contain chunk documents
   - Each chunk has `parent_document_id` referencing its parent
   - `raw_content` holds the text content
   - `metadata` preserves source, title, description, headings, fetched_at

## Requirements

### Functional Requirements

#### FR1: Service Function Signature
```python
def build_learning_resource_index(
    self,
    urls: list[str] | None = None,
    save_embeddings_path: str = "learning_resource_embeddings.npy",
    chunk_size: int | None = None,
    chunk_overlap: int = 100,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> dict:
```

**Parameters:**
- `urls`: Optional list of URLs to fetch. If None, fetches from sitemap
- `save_embeddings_path`: Path for caching embeddings (relative to `config.EMBEDDINGS_DIR`)
- `chunk_size`: Maximum characters per chunk. If None, uses `config.CHUNK_SIZE` (default: 800)
- `chunk_overlap`: Overlap between chunks (default: 100)
- `progress_callback`: Optional callback for progress updates with signature `(stage: str, current: int, total: int)`

**Returns:**
```python
{
    "total_documents": int,      # Number of parent documents processed
    "total_chunks": int,         # Total chunks created across all documents
    "total_vectors": int,        # Number of vectors added to FAISS index
    "failures": list[FetchError], # Any fetch failures
    "embeddings_cached": bool,   # Whether embeddings were loaded from cache
}
```

#### FR2: Pipeline Stages

The function orchestrates these stages in sequence:

1. **Fetch Stage**: Use `LearningResourceManager` to fetch articles
   - If `urls` is None, first call `fetch_sitemap()` to get URLs
   - Call `fetch_all(urls)` to batch fetch articles
   - Track failures in result

2. **Document Conversion Stage**: Convert articles to chunked documents
   - Call `to_documents(articles, chunk_size, chunk_overlap)`
   - Produces `list[CustomDocument]` with hierarchical parent-chunk structure

3. **Embedding Stage**: Generate embeddings for all chunks
   - Extract all chunks from parent documents
   - For each chunk, call `embedding_model.embed(chunk.raw_content)`
   - Support caching: try loading from `save_embeddings_path` first
   - If cache miss, generate and save embeddings

4. **Index Building Stage**: Create FAISS index
   - Create `IndexHNSWFlat(dim, config.FAISS_HNSW_M)`
   - **Important**: Ensure embeddings are `dtype=np.float32` (FAISS requirement)
   - Add all chunk embeddings to index
   - Store mapping from FAISS index to chunk document IDs

5. **Metadata Storage Stage**: Persist chunk metadata for retrieval
   - Store chunk documents with their embeddings index positions
   - Enable retrieval of chunk content and parent document on query

#### FR3: Chunk-to-Index Mapping

Maintain a mapping structure to enable retrieval:
```python
self.chunk_index_map: dict[int, str]  # FAISS index -> chunk document_id
self.chunks_store: dict[str, CustomDocument]  # document_id -> chunk document
self.parent_store: dict[str, CustomDocument]  # document_id -> parent document
```

#### FR4: Integration with Existing RAG.query()

The existing `query()` method should work with the new index:
- Query returns FAISS indices
- Use `chunk_index_map` to get chunk document_id
- Use `chunks_store` to retrieve chunk content
- Use `parent_store` to retrieve parent document context

### Non-Functional Requirements

#### NFR1: Error Handling
- Fetch failures should not abort the entire pipeline
- Log warnings for individual failures, continue processing
- Return failures in result for caller inspection
- Raise exceptions only for critical errors (e.g., no successful fetches)

#### NFR2: Performance
- Support embedding caching to avoid redundant API calls
- Use existing `save_embeddings()` and `load_embeddings()` methods
- Progress callback for long-running operations

#### NFR3: Logging
- Log at INFO level: stage transitions, summary counts
- Log at DEBUG level: individual document/chunk processing
- Log at WARNING level: recoverable errors (fetch failures)
- Log at ERROR level: critical failures

#### NFR4: Consistency with Existing Code
- Follow existing patterns in `rag.py` for index building
- Use `config` module for default values
- Use `utils.logger.get_logger(__name__)` for logging

## Technical Design

### New Instance Variables for RAG Class

```python
class RAG:
    def __init__(self, embedding_model: EmbeddingModel, index_path: str):
        # Existing
        self.embedding_model = embedding_model
        self.index_path = index_path
        self.index = None

        # New: For learning resource support
        self.chunk_index_map: dict[int, str] = {}  # FAISS index -> chunk doc_id
        self.chunks_store: dict[str, CustomDocument] = {}  # doc_id -> chunk
        self.parent_store: dict[str, CustomDocument] = {}  # doc_id -> parent
        self.learning_resource_manager: LearningResourceManager | None = None
```

### Method Implementation Outline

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
        save_embeddings_path: Cache path for embeddings.
        chunk_size: Max characters per chunk (default: config.CHUNK_SIZE).
        chunk_overlap: Overlap between chunks.
        progress_callback: Optional callback(stage, current, total).

    Returns:
        Dict with processing statistics and any failures.

    Raises:
        ValueError: If no articles could be fetched.
        NetworkError: If sitemap fetch fails (when urls is None).
    """
    chunk_size = chunk_size or config.CHUNK_SIZE

    # Initialize manager if needed
    if self.learning_resource_manager is None:
        self.learning_resource_manager = LearningResourceManager()

    # Stage 1: Fetch
    if progress_callback:
        progress_callback("fetch", 0, 1)

    if urls is None:
        page_urls = self.learning_resource_manager.fetch_sitemap()
        urls = [pu.url for pu in page_urls]

    batch_result = self.learning_resource_manager.fetch_all(urls=urls)

    if not batch_result.items:
        raise ValueError("No articles could be fetched")

    # Stage 2: Convert to documents
    if progress_callback:
        progress_callback("convert", 0, len(batch_result.items))

    documents = self.learning_resource_manager.to_documents(
        batch_result.items,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    # Collect all chunks
    all_chunks = []
    for doc in documents:
        self.parent_store[doc.document_id] = doc
        for chunk in doc.chunks:
            all_chunks.append(chunk)
            self.chunks_store[chunk.document_id] = chunk

    # Stage 3: Generate embeddings (with caching)
    embeddings_full_path = config.EMBEDDINGS_DIR / "learning_resource" / save_embeddings_path
    embeddings = np.array([])
    embeddings_cached = False

    try:
        embeddings = self.embedding_model.load_embeddings(str(embeddings_full_path))
        if len(embeddings) == len(all_chunks):
            embeddings_cached = True
            logger.info(f"Loaded {len(embeddings)} embeddings from cache")
        else:
            logger.warning("Cache size mismatch, regenerating embeddings")
            embeddings = np.array([])
    except (FileNotFoundError, IOError):
        pass

    if embeddings.size == 0:
        embeddings = []
        for i, chunk in enumerate(all_chunks):
            if progress_callback:
                progress_callback("embed", i + 1, len(all_chunks))
            embedding = self.embedding_model.embed(chunk.raw_content)
            embeddings.append(embedding)
        # FAISS requires float32 dtype
        embeddings = np.array(embeddings, dtype=np.float32)

        # Save to cache
        self.embedding_model.save_embeddings(embeddings, str(embeddings_full_path))

    # Stage 4: Build FAISS index
    if progress_callback:
        progress_callback("index", 0, 1)

    dim = embeddings[0].shape[0]
    self.index = faiss.IndexHNSWFlat(dim, config.FAISS_HNSW_M)

    for i, (embedding, chunk) in enumerate(zip(embeddings, all_chunks)):
        self.index.add(embedding.reshape(1, dim))
        self.chunk_index_map[i] = chunk.document_id

    if progress_callback:
        progress_callback("complete", 1, 1)

    return {
        "total_documents": len(documents),
        "total_chunks": len(all_chunks),
        "total_vectors": self.index.ntotal,
        "failures": batch_result.failures,
        "embeddings_cached": embeddings_cached,
    }
```

### Enhanced Query Method (Optional Enhancement)

Consider adding a new method for richer query results:

```python
def query_learning_resources(
    self,
    query_text: str,
    k: int = 5
) -> list[dict]:
    """
    Query learning resources and return enriched results.

    Returns:
        List of dicts with:
        - distance: float
        - chunk_id: str
        - chunk_content: str
        - parent_id: str
        - title: str
        - source: str (URL)
    """
    base_results = self.query(query_text, k)

    enriched = []
    for result in base_results:
        idx = result["index"]
        chunk_id = self.chunk_index_map.get(idx)
        if chunk_id and chunk_id in self.chunks_store:
            chunk = self.chunks_store[chunk_id]
            parent = self.parent_store.get(chunk.parent_document_id)
            enriched.append({
                "distance": result["distance"],
                "chunk_id": chunk_id,
                "chunk_content": chunk.raw_content,
                "parent_id": chunk.parent_document_id,
                "title": chunk.metadata.get("title", ""),
                "source": chunk.metadata.get("source", ""),
            })

    return enriched
```

## File Changes Required

### 1. `rag.py` - Primary Changes

- Add imports for `LearningResourceManager`, `CustomDocument`, `FetchError`
- Add new instance variables for chunk/parent stores
- Add `build_learning_resource_index()` method
- Optionally add `query_learning_resources()` method

### 2. No Changes Required

The following files already have all necessary functionality:
- `service/embedding/embedding.py` - Already has `embed()`, `save_embeddings()`, `load_embeddings()`
- `service/resource_manager/learning_resource_manager.py` - Already has complete fetch and document conversion
- `models/document.py` - Already has `CustomDocument` with hierarchical structure
- `config.py` - Already has `EMBEDDINGS_DIR`, `CHUNK_SIZE`, `FAISS_HNSW_M`

## Testing Strategy

### Unit Tests

1. **Test successful pipeline execution**
   - Mock `LearningResourceManager` fetch methods
   - Mock `OpenAIEmbeddingModel.embed()`
   - Verify all stages complete
   - Verify return statistics are correct

2. **Test embedding caching**
   - First call should generate and save embeddings
   - Second call should load from cache
   - Cache size mismatch should regenerate

3. **Test partial fetch failures**
   - Some URLs fail, others succeed
   - Pipeline should continue with successful fetches
   - Failures should be returned in result

4. **Test progress callback**
   - Verify callback is called for each stage
   - Verify (current, total) values are correct

5. **Test query integration**
   - Build index with test documents
   - Query returns correct chunk content
   - Parent document can be retrieved

### Integration Tests

1. **End-to-end with mock HTTP**
   - Use `responses` library to mock HTTP requests
   - Test full pipeline from sitemap to indexed documents

## Example Usage

```python
from rag import RAG
from service.embedding.embedding import OpenAIEmbeddingModel

# Initialize
embedding_model = OpenAIEmbeddingModel()
rag = RAG(embedding_model, "./learning_resource_index.faiss")

# Build index from sitemap
result = rag.build_learning_resource_index()
print(f"Indexed {result['total_chunks']} chunks from {result['total_documents']} documents")

# Or build from specific URLs
urls = ["https://effecthouse.tiktok.com/learn/guides/getting-started"]
result = rag.build_learning_resource_index(urls=urls)

# Save index
rag.save_index("./learning_resource_index.faiss")

# Query
results = rag.query("How do I create a face filter?", k=5)
# Or with enriched results:
results = rag.query_learning_resources("How do I create a face filter?", k=5)
for r in results:
    print(f"[{r['title']}] {r['chunk_content'][:100]}...")
```

## Acceptance Criteria

1. **AC1**: `build_learning_resource_index()` successfully fetches articles, creates embeddings, and builds FAISS index
2. **AC2**: Embedding caching works - second run loads from cache instead of regenerating
3. **AC3**: Fetch failures are captured but don't abort the pipeline
4. **AC4**: Progress callback is called with correct stage and count information
5. **AC5**: Query returns relevant chunks with correct metadata
6. **AC6**: Parent documents can be retrieved from chunk results
7. **AC7**: All existing `rag.py` functionality continues to work unchanged

## Known Limitations

1. **Cache invalidation is count-based only**: The embedding cache is invalidated only when the number of chunks changes. If content changes but chunk count stays the same, stale cached embeddings will be used.
   - Workaround: Delete the cache file manually or use a different `save_embeddings_path`
   - Future enhancement: Consider adding content hashing for cache validation

2. **In-memory metadata stores**: `chunks_store` and `parent_store` are in-memory only. After restarting the application, the FAISS index can be loaded but `query_learning_resources()` will fail because the stores are empty.
   - Workaround: Re-run `build_learning_resource_index()` after restart
   - Future enhancement: Add `save_metadata()` / `load_metadata()` methods

## Open Questions

1. **Persistence of chunk/parent stores**: Should these be persisted to disk alongside the FAISS index? Currently they're in-memory only.
   - Recommendation: Add `save_metadata()` and `load_metadata()` methods using pickle or JSON

2. **Concurrent embedding generation**: Should we use threading/async for embedding API calls?
   - Recommendation: Start with sequential, add parallelism if performance is an issue

3. **Incremental updates**: How to handle adding new URLs to an existing index?
   - Recommendation: Out of scope for initial implementation, design for future enhancement
