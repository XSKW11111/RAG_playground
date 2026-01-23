<!--
SYNC IMPACT REPORT
==================
Version change: 0.0.0 → 1.0.0
Bump rationale: Initial constitution ratification (MAJOR)

Modified principles: N/A (initial version)

Added sections:
- Core Principles (5 principles)
- Additional Constraints (Technology Stack Requirements)
- Development Workflow (Code Review & Quality Gates)
- Governance

Removed sections: N/A (initial version)

Templates requiring updates:
- .specify/templates/plan-template.md: ✅ Compatible (Constitution Check section exists)
- .specify/templates/spec-template.md: ✅ Compatible (Requirements/Testing sections align)
- .specify/templates/tasks-template.md: ✅ Compatible (TDD workflow supported)

Follow-up TODOs: None
-->

# RAG Playground Constitution

## Core Principles

### I. Test-First Development (NON-NEGOTIABLE)

All new functionality MUST follow Test-Driven Development:

1. Tests MUST be written before implementation code
2. Tests MUST fail before implementation begins (Red phase)
3. Implementation MUST make tests pass with minimal code (Green phase)
4. Code MUST be refactored while keeping tests green (Refactor phase)

**Rationale**: TDD ensures design emerges from requirements, prevents over-engineering, and guarantees test coverage. For a RAG system handling user queries, untested code poses reliability and accuracy risks.

### II. API Contract Integrity

The REST API MUST maintain consistent, predictable behavior:

1. All endpoints MUST validate input at system boundaries
2. Error responses MUST use structured JSON with meaningful messages
3. Response formats MUST remain backward-compatible within major versions
4. Query parameters MUST have documented defaults and limits (`k`, `query` length)

**Rationale**: The `/query` endpoint is the primary user interface. Inconsistent API behavior erodes trust and complicates client integration.

### III. Embedding Pipeline Reliability

The ML/embedding pipeline MUST produce consistent, reproducible results:

1. Embedding model changes MUST trigger full index rebuilds
2. Cached embeddings MUST be invalidated when model or dimensions change
3. FAISS index configuration MUST be documented and version-controlled
4. Embedding dimensions MUST match between indexing and query operations

**Rationale**: RAG accuracy depends on embedding consistency. Mismatched embeddings or stale caches produce incorrect search results that are difficult to debug.

### IV. Configuration Transparency

All configuration MUST be centralized, validated, and documented:

1. Environment variables MUST be the single source of configuration
2. Configuration validation MUST run at startup and fail fast on errors
3. Defaults MUST be documented in `config.py` and README
4. Sensitive values (API keys) MUST never be logged or committed

**Rationale**: Centralized configuration prevents "works on my machine" issues and enables secure, reproducible deployments.

### V. Simplicity and YAGNI

Code complexity MUST be justified by current requirements:

1. Start with the simplest solution that meets requirements
2. Do NOT add features, abstractions, or configurability for hypothetical future needs
3. Prefer inline code over premature abstraction (three similar lines > one obscure helper)
4. Remove unused code completely—no commented-out code, no backward-compatibility shims

**Rationale**: A RAG playground is for experimentation and learning. Over-engineering obscures core concepts and slows iteration.

## Additional Constraints

### Technology Stack Requirements

| Component | Requirement | Rationale |
|-----------|-------------|-----------|
| Python | 3.10+ | Type hints, match statements, modern async |
| Embeddings | OpenAI API | Consistent, high-quality embeddings |
| Vector Store | FAISS | Fast similarity search, well-documented |
| API Framework | Flask | Simple, sufficient for single-endpoint API |
| Testing | pytest | Standard Python testing, good fixture support |

### Security Requirements

1. API keys MUST be loaded from environment variables, never hardcoded
2. Flask debug mode MUST be disabled in production (`FLASK_DEBUG=false`)
3. Input validation MUST reject queries exceeding `MAX_QUERY_LENGTH`
4. Production deployments SHOULD use rate limiting and authentication

## Development Workflow

### Code Review Requirements

1. All changes MUST pass existing tests before merge
2. New functionality MUST include corresponding tests
3. Configuration changes MUST be documented in README
4. API changes MUST update example requests/responses

### Quality Gates

1. **Pre-commit**: Linting and formatting checks
2. **CI Pipeline**: Full test suite execution
3. **Coverage**: Test coverage SHOULD NOT decrease (soft gate)
4. **Documentation**: README MUST reflect current functionality

### Commit Standards

1. Use conventional commit format: `type(scope): description`
2. Types: `feat`, `fix`, `docs`, `test`, `refactor`, `chore`
3. Reference issue numbers when applicable

## Governance

### Amendment Procedure

1. Proposed changes MUST be documented with rationale
2. Changes affecting principles require explicit team acknowledgment
3. All amendments MUST update the version and `LAST_AMENDED_DATE`

### Versioning Policy

- **MAJOR**: Principle removal, redefinition, or backward-incompatible governance changes
- **MINOR**: New principle added, existing guidance materially expanded
- **PATCH**: Clarifications, wording fixes, non-semantic refinements

### Compliance Review

1. Constitution MUST be referenced during feature planning (`/speckit.plan`)
2. Plan documents MUST include a Constitution Check section
3. PRs violating principles MUST document justification in Complexity Tracking

### Authoritative Guidance

This constitution supersedes all other practices. For runtime development guidance, refer to `README.md` and project documentation in `docs/`.

**Version**: 1.0.0 | **Ratified**: 2026-01-22 | **Last Amended**: 2026-01-22
