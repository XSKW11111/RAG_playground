# Implementation Tasks: Learning Resource Embedding Service

## Overview

This document contains the implementation tasks for the Learning Resource Embedding Service. Each task is atomic and can be completed independently (respecting dependencies).

**Specification**: `learning_resource_embedding_service.md`
**Plan**: `learning_resource_embedding_service.plan.md`

---

## Task Summary

| ID | Task | File | Priority | Dependencies | Est. LoC |
|----|------|------|----------|--------------|----------|
| T1 | Add imports to rag.py | `rag.py` | High | None | 6 |
| T2 | Add instance variables to RAG.__init__ | `rag.py` | High | T1 | 5 |
| T3 | Implement build_learning_resource_index() | `rag.py` | High | T2 | 90 |
| T4 | Implement query_learning_resources() | `rag.py` | Medium | T3 | 35 |
| T5 | Write test for instance variable initialization | `tests/test_rag.py` | Medium | T2 | 20 |
| T6 | Write test for successful pipeline execution | `tests/test_rag.py` | High | T3 | 50 |
| T7 | Write test for embedding caching | `tests/test_rag.py` | High | T3 | 40 |
| T8 | Write test for cache size mismatch | `tests/test_rag.py` | Medium | T3 | 35 |
| T9 | Write test for partial fetch failures | `tests/test_rag.py` | Medium | T3 | 35 |
| T10 | Write test for all fetches fail | `tests/test_rag.py` | Medium | T3 | 25 |
| T11 | Write test for progress callback | `tests/test_rag.py` | Low | T3 | 40 |
| T12 | Write test for query_learning_resources success | `tests/test_rag.py` | Medium | T4 | 45 |
| T13 | Write test for query without index | `tests/test_rag.py` | Medium | T4 | 20 |
| T14 | Write test for sitemap fetch | `tests/test_rag.py` | Low | T3 | 35 |
| T15 | Run all tests and verify | - | High | T5-T14, T16 | - |
| T16 | Write test for parent document retrieval | `tests/test_rag.py` | Medium | T3 | 30 |

**Total Estimated LoC**: ~486

---

## Task Details

### T1: Add imports to rag.py

**File**: `rag.py`
**Location**: After line 8 (after existing imports)
**Priority**: High
**Dependencies**: None

**Description**:
Add the necessary imports for learning resource support.

**Code to add**:
```python
from typing import Callable

from service.resource_manager.learning_resource_manager import LearningResourceManager
from models.document import CustomDocument
from utils.fetch_models import FetchError
from utils.errors import NetworkError
```

**Acceptance Criteria**:
- [ ] All imports resolve without errors
- [ ] No circular import issues
- [ ] Existing functionality unchanged

---

### T2: Add instance variables to RAG.__init__

**File**: `rag.py`
**Location**: Inside `__init__` method, after line 17 (`self.index = None`)
**Priority**: High
**Dependencies**: T1

**Description**:
Add new instance variables to support learning resource indexing and retrieval.

**Code to add** (after `self.index = None`):
```python
        # Learning resource support
        self.chunk_index_map: dict[int, str] = {}  # FAISS index -> chunk document_id
        self.chunks_store: dict[str, CustomDocument] = {}  # document_id -> chunk
        self.parent_store: dict[str, CustomDocument] = {}  # document_id -> parent
        self.learning_resource_manager: LearningResourceManager | None = None
```

**Acceptance Criteria**:
- [ ] Variables initialized to empty dict / None
- [ ] Type hints are correct
- [ ] Existing tests still pass

---

### T3: Implement build_learning_resource_index()

**File**: `rag.py`
**Location**: After `embed_text()` method (after line 88)
**Priority**: High
**Dependencies**: T2

**Description**:
Implement the main pipeline method that orchestrates fetching, document conversion, embedding, and index building.

**Method signature**:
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

**Implementation requirements**:
1. Initialize `LearningResourceManager` lazily if needed
2. **Stage 1 - Fetch**: If `urls` is None, fetch sitemap first; then fetch all articles
3. **Stage 2 - Convert**: Convert articles to `CustomDocument` with chunks
4. **Stage 3 - Embed**: Try loading cached embeddings; if miss, generate and save
5. **Stage 4 - Index**: Build FAISS `IndexHNSWFlat` and populate `chunk_index_map`
6. Clear stores before populating (support re-indexing)
7. Call `progress_callback` at each stage transition
8. Return statistics dict with `total_documents`, `total_chunks`, `total_vectors`, `failures`, `embeddings_cached`
9. Raise `ValueError` if no articles fetched
10. **CRITICAL**: Use `dtype=np.float32` when creating embedding arrays (FAISS requirement)

**Acceptance Criteria**:
- [ ] Method builds FAISS index from URLs
- [ ] Embedding caching works (load/save)
- [ ] Progress callback is invoked correctly
- [ ] Returns correct statistics
- [ ] Raises ValueError when no articles fetched
- [ ] Stores (chunk_index_map, chunks_store, parent_store) populated correctly

---

### T4: Implement query_learning_resources()

**File**: `rag.py`
**Location**: After `query()` method (after line 120)
**Priority**: Medium
**Dependencies**: T3

**Description**:
Implement enriched query method that returns chunk content and metadata.

**Method signature**:
```python
def query_learning_resources(self, query_text: str, k: int = 5) -> list[dict]:
```

**Implementation requirements**:
1. Validate `chunk_index_map` is not empty; raise `ValueError` if empty
2. Call `self.query()` to get base results
3. For each result, look up chunk via `chunk_index_map` and `chunks_store`
4. Return enriched results with: `distance`, `chunk_id`, `chunk_content`, `parent_id`, `title`, `source`
5. Log warnings but continue if mapping/chunk not found

**Acceptance Criteria**:
- [ ] Returns enriched results with chunk content
- [ ] Metadata (title, source) included in results
- [ ] Raises ValueError when called without building index first
- [ ] Gracefully handles missing mappings (logs warning, continues)

---

### T5: Write test for instance variable initialization

**File**: `tests/test_rag.py`
**Location**: New test class `TestRAGLearningResources`
**Priority**: Medium
**Dependencies**: T2

**Description**:
Test that new instance variables are properly initialized.

**Test case**:
```python
def test_init_learning_resource_variables(self):
    """Test new instance variables are initialized correctly."""
    # Create RAG instance
    # Assert chunk_index_map == {}
    # Assert chunks_store == {}
    # Assert parent_store == {}
    # Assert learning_resource_manager is None
```

**Acceptance Criteria**:
- [ ] Test passes
- [ ] Verifies all 4 new instance variables

---

### T6: Write test for successful pipeline execution

**File**: `tests/test_rag.py`
**Location**: `TestRAGLearningResources` class
**Priority**: High
**Dependencies**: T3

**Description**:
Test that `build_learning_resource_index()` successfully completes all stages.

**Test requirements**:
- Mock `LearningResourceManager` with test articles
- Mock `OpenAIEmbeddingModel.embed()` to return test embeddings
- Mock `load_embeddings` to raise `FileNotFoundError` (no cache)
- Verify return dict has correct keys and values
- Verify FAISS index has correct number of vectors
- Verify stores are populated
- **Verify parent_store is populated correctly**
- **Verify chunks have valid parent_document_id references**

**Acceptance Criteria**:
- [ ] Test passes with mocked dependencies
- [ ] Verifies return statistics are correct
- [ ] Verifies index built with correct vector count
- [ ] Verifies parent_store contains parent documents
- [ ] Verifies chunk.parent_document_id exists in parent_store

---

### T7: Write test for embedding caching

**File**: `tests/test_rag.py`
**Location**: `TestRAGLearningResources` class
**Priority**: High
**Dependencies**: T3

**Description**:
Test that embeddings are loaded from cache when available.

**Test requirements**:
- Mock `load_embeddings` to return pre-computed embeddings
- Verify `embed()` is NOT called
- Verify `embeddings_cached=True` in result
- Verify `save_embeddings` is NOT called

**Acceptance Criteria**:
- [ ] Test passes
- [ ] Confirms no embedding API calls when cache hit
- [ ] Confirms `embeddings_cached=True`

---

### T8: Write test for cache size mismatch

**File**: `tests/test_rag.py`
**Location**: `TestRAGLearningResources` class
**Priority**: Medium
**Dependencies**: T3

**Description**:
Test that cache size mismatch triggers regeneration.

**Test requirements**:
- Mock `load_embeddings` to return wrong-sized array
- Verify `embed()` IS called for each chunk
- Verify `embeddings_cached=False` in result
- Verify `save_embeddings` IS called with new embeddings

**Acceptance Criteria**:
- [ ] Test passes
- [ ] Confirms embeddings regenerated on size mismatch
- [ ] Confirms new embeddings saved to cache

---

### T9: Write test for partial fetch failures

**File**: `tests/test_rag.py`
**Location**: `TestRAGLearningResources` class
**Priority**: Medium
**Dependencies**: T3

**Description**:
Test that pipeline continues when some fetches fail.

**Test requirements**:
- Mock `fetch_all` to return `BatchFetchResult` with some items and some failures
- Verify pipeline completes successfully
- Verify `failures` in result contains the fetch errors
- Verify successful items are indexed

**Acceptance Criteria**:
- [ ] Test passes
- [ ] Confirms pipeline continues with partial failures
- [ ] Confirms failures returned in result

---

### T10: Write test for all fetches fail

**File**: `tests/test_rag.py`
**Location**: `TestRAGLearningResources` class
**Priority**: Medium
**Dependencies**: T3

**Description**:
Test that `ValueError` is raised when all fetches fail.

**Test requirements**:
- Mock `fetch_all` to return `BatchFetchResult` with empty items
- Verify `ValueError` is raised
- Verify error message mentions failures

**Acceptance Criteria**:
- [ ] Test passes
- [ ] Confirms ValueError raised
- [ ] Error message is descriptive

---

### T11: Write test for progress callback

**File**: `tests/test_rag.py`
**Location**: `TestRAGLearningResources` class
**Priority**: Low
**Dependencies**: T3

**Description**:
Test that progress callback is called with correct stages and values.

**Test requirements**:
- Create mock callback function
- Call `build_learning_resource_index` with callback
- Verify callback called with stages: "fetch", "convert", "embed", "index", "complete"
- Verify (current, total) values make sense

**Acceptance Criteria**:
- [ ] Test passes
- [ ] All stages reported to callback
- [ ] Current/total values are correct

---

### T12: Write test for query_learning_resources success

**File**: `tests/test_rag.py`
**Location**: `TestRAGLearningResources` class
**Priority**: Medium
**Dependencies**: T4

**Description**:
Test that `query_learning_resources()` returns enriched results.

**Test requirements**:
- Build index with test documents (using mocks)
- Call `query_learning_resources`
- Verify results contain: `distance`, `chunk_id`, `chunk_content`, `parent_id`, `title`, `source`
- Verify chunk content matches expected

**Acceptance Criteria**:
- [ ] Test passes
- [ ] All expected fields present in results
- [ ] Content matches expected chunk text

---

### T13: Write test for query without index

**File**: `tests/test_rag.py`
**Location**: `TestRAGLearningResources` class
**Priority**: Medium
**Dependencies**: T4

**Description**:
Test that `ValueError` is raised when querying without building index.

**Test requirements**:
- Create RAG instance without calling `build_learning_resource_index`
- Call `query_learning_resources`
- Verify `ValueError` is raised
- Verify error message mentions building index first

**Acceptance Criteria**:
- [ ] Test passes
- [ ] ValueError raised with helpful message

---

### T14: Write test for sitemap fetch

**File**: `tests/test_rag.py`
**Location**: `TestRAGLearningResources` class
**Priority**: Low
**Dependencies**: T3

**Description**:
Test that sitemap is fetched when `urls=None`.

**Test requirements**:
- Mock `fetch_sitemap` to return test `PageUrl` objects
- Call `build_learning_resource_index(urls=None)`
- Verify `fetch_sitemap()` was called
- Verify `fetch_all()` received URLs from sitemap

**Acceptance Criteria**:
- [ ] Test passes
- [ ] Confirms sitemap fetched when urls not provided
- [ ] URLs from sitemap passed to fetch_all

---

### T16: Write test for parent document retrieval

**File**: `tests/test_rag.py`
**Location**: `TestRAGLearningResources` class
**Priority**: Medium
**Dependencies**: T3

**Description**:
Test that parent documents can be retrieved from chunks via `parent_document_id`.

**Test requirements**:
- Build index with test documents (using mocks)
- Get a chunk from `chunks_store`
- Retrieve parent using `chunk.parent_document_id` from `parent_store`
- Verify parent document content and metadata match expected values

**Test case**:
```python
def test_parent_document_retrieval(self):
    """Test that parent documents can be retrieved from chunks."""
    # Build index with mocked data
    # ...

    # Get any chunk from chunks_store
    chunk_id = list(rag.chunks_store.keys())[0]
    chunk = rag.chunks_store[chunk_id]

    # Verify chunk has parent_document_id
    assert chunk.parent_document_id is not None

    # Retrieve parent from parent_store
    parent = rag.parent_store.get(chunk.parent_document_id)

    # Verify parent exists and has expected properties
    assert parent is not None
    assert parent.document_id == chunk.parent_document_id
    assert chunk in parent.chunks
    assert parent.metadata.get("source") is not None
```

**Acceptance Criteria**:
- [ ] Test passes
- [ ] Confirms parent can be retrieved via parent_document_id
- [ ] Confirms parent contains the chunk in its chunks list
- [ ] Confirms parent has expected metadata

---

### T15: Run all tests and verify

**Priority**: High
**Dependencies**: T5-T14, T16

**Description**:
Run the full test suite and verify all tests pass.

**Commands**:
```bash
# Run all RAG tests
pytest tests/test_rag.py -v

# Run with coverage
pytest tests/test_rag.py --cov=rag --cov-report=term-missing
```

**Acceptance Criteria**:
- [ ] All existing tests pass (no regressions)
- [ ] All new tests pass
- [ ] No import errors or runtime errors

---

## Implementation Order

**Phase 1: Core Implementation** (T1 → T2 → T3 → T4)
1. T1: Add imports
2. T2: Add instance variables
3. T3: Implement `build_learning_resource_index()`
4. T4: Implement `query_learning_resources()`

**Phase 2: Critical Tests** (T5, T6, T7)
5. T5: Test instance variables
6. T6: Test successful pipeline
7. T7: Test embedding caching

**Phase 3: Edge Case Tests** (T8, T9, T10)
8. T8: Test cache mismatch
9. T9: Test partial failures
10. T10: Test all failures

**Phase 4: Additional Tests** (T11, T12, T13, T14, T16)
11. T11: Test progress callback
12. T12: Test query success
13. T13: Test query without index
14. T14: Test sitemap fetch
15. T16: Test parent document retrieval

**Phase 5: Verification** (T15)
16. T15: Run all tests

---

## Verification Checklist

After completing all tasks:

- [ ] All imports resolve correctly
- [ ] RAG class initializes without errors
- [ ] `build_learning_resource_index()` completes successfully with test data
- [ ] Embedding caching works (second run loads from cache)
- [ ] `query_learning_resources()` returns enriched results
- [ ] Parent documents can be retrieved from chunks via `parent_document_id`
- [ ] Embeddings are created with `dtype=np.float32` for FAISS compatibility
- [ ] All existing tests pass (no regressions)
- [ ] All new tests pass
- [ ] Code follows existing patterns in the codebase
