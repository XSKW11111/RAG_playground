<!--
Sync Impact Report:
Version change: Template → 1.0.0
Modified principles: N/A (initial creation)
Added sections: Branch Naming Convention (Development Workflow)
Removed sections: N/A
Templates requiring updates:
  ✅ plan-template.md - Branch naming convention referenced in Constitution Check
  ✅ spec-template.md - Branch naming convention referenced in feature branch format
  ✅ tasks-template.md - No changes needed (task organization unaffected)
  ⚠ checklist-template.md - May need branch naming validation items (manual review recommended)
Follow-up TODOs: None
-->

# RAG Playground Constitution

## Core Principles

### I. Test-First Development (NON-NEGOTIABLE)

All features MUST follow Test-Driven Development (TDD) methodology: Tests written → User approved → Tests fail → Then implement. The Red-Green-Refactor cycle is strictly enforced. This ensures code quality, prevents regressions, and maintains confidence in the codebase.

### II. Modular Architecture

The codebase MUST maintain clear separation of concerns with service modules. Each service module (e.g., embedding, resource_manager) MUST be self-contained, independently testable, and have a clear, documented purpose. This enables maintainability, testability, and future extensibility.

### III. Configuration Management

All configuration MUST be centralized via environment variables and managed through `config.py`. Sensitive values (e.g., API keys) MUST NEVER be committed to version control. This ensures security, flexibility across environments, and ease of deployment.

### IV. Observability

Structured logging MUST be implemented throughout the application using the centralized logging utilities. All critical operations, errors, and state changes MUST be logged with appropriate levels. This enables debugging, monitoring, and operational visibility.

### V. Input Validation

All API endpoints and public interfaces MUST validate input at boundaries. Validation MUST include type checking, length limits, format validation, and business rule enforcement. Invalid input MUST return clear, actionable error messages. This prevents security vulnerabilities and improves user experience.

## Development Workflow

### Branch Naming Convention

All Git branches MUST follow the `feat|fix|chore` prefix convention:

- `feat/` - New features or functionality
- `fix/` - Bug fixes and corrections
- `chore/` - Maintenance tasks, dependencies, tooling, documentation

Branch names MUST be descriptive and follow the format: `<prefix>/<brief-description>` (e.g., `feat/add-user-authentication`, `fix/embedding-cache-issue`, `chore/update-dependencies`). This convention enables clear categorization, automated tooling integration, and improved project navigation.

## Code Quality Standards

### Type Hints

All function signatures MUST include type hints. This improves code readability, enables static analysis, and helps prevent type-related bugs.

### Documentation

All public functions, classes, and modules MUST include comprehensive docstrings. Documentation MUST explain purpose, parameters, return values, and any exceptions raised.

### Error Handling

All operations that can fail MUST include appropriate error handling with meaningful error messages. Errors MUST be logged and returned to users in a clear, actionable format.

## Governance

This constitution supersedes all other development practices and guidelines. All pull requests and code reviews MUST verify compliance with these principles. Any violations or exceptions MUST be explicitly justified and documented.

Amendments to this constitution require:

1. Documentation of the proposed change and rationale
2. Update to this file with version increment following semantic versioning:
   - MAJOR: Backward incompatible governance/principle removals or redefinitions
   - MINOR: New principle/section added or materially expanded guidance
   - PATCH: Clarifications, wording, typo fixes, non-semantic refinements
3. Propagation of changes to dependent templates and documentation
4. Update of the Sync Impact Report at the top of this file

All team members are responsible for understanding and adhering to these principles. When in doubt, prioritize clarity, testability, and maintainability.

**Version**: 1.0.0 | **Ratified**: 2026-01-22 | **Last Amended**: 2026-01-22
