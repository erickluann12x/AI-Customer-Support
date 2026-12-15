# AI Customer Support

This project is part of the 100 Days of Software & AI Engineering challenge. The backend includes local Ollama generation and embeddings, bounded synthetic order lookup, and optional retrieval-augmented generation (RAG) over fictional policies.

## Architecture and responsibilities

- Use a layered monolith built with Python, FastAPI, and Pydantic. Use Pytest for automated tests.
- Routers own HTTP handling. They accept requests, call services, and translate results and errors into HTTP responses.
- Pydantic schemas define and validate request and response contracts. Keep business rules in services.
- Services contain business logic. Keep them callable independently of FastAPI requests, responses, and HTTP exceptions.
- Keep the dependency flow from routers to services. Services must never depend on routers.
- Keep provider integrations behind the existing async contracts. Use loopback Ollama, the bundled synthetic corpus and the in-memory retrieval index. Keep tool authorization and policy retrieval on separate paths.
- Preserve the shared support deadline, cancellation propagation and allowlisted logging. Keep customer content, generated text, retrieved passages and vectors out of logs.

## Python and implementation

- Use `snake_case` for modules, functions, methods, and variables, `PascalCase` for classes, and `UPPER_SNAKE_CASE` for constants.
- Add type hints to parameters and return values of new or changed functions, including `-> None` where applicable. Use concrete types where possible and annotate Pydantic fields.
- Follow KISS and YAGNI. Prefer direct implementations, reuse suitable existing code, and keep dependencies between layers small and explicit. Introduce abstractions and dependencies only when the assigned task requires them.
- Make small, focused changes. Inspect existing code and instructions first, preserve existing work, and edit only files necessary for the assigned task. Leave unrelated features and refactors out of scope.

## Automated tests and verification

- Use Pytest to cover new or changed behavior. Test service rules directly and verify API contracts through FastAPI endpoints when HTTP behavior changes. Cover relevant success, validation, and error cases.
- Keep tests deterministic and independent of external services. Include a regression test when fixing a bug that existing tests do not cover.
- Run simulated grounded checks with `python -m evals.grounded_runner`. Real local model evaluations require explicit opt-in. Keep historical support and retrieval labels versioned separately.
- Before reporting completion, run the relevant tests and configured checks, review the diff and Git status, and confirm that the deliverables match the task. For documentation-only work, verify the document and the scope of file changes.
- Report what was checked and disclose failing or unrun checks, uncertainties, and architectural conflicts.

## Agent boundaries

- Obtain authorization before overwriting existing work.
- Never access production environments or credentials. Never expose secrets in code, logs, tool output, or reports.
- Never run destructive commands. Create commits or push changes only with explicit authorization.
