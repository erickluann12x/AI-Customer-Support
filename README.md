# AI Customer Support

An AI customer support application developed as part of the 100 Days of Software & AI Engineering challenge.

The current stage sets up a Python 3.14 project for a layered FastAPI application with Pydantic and Pytest. The project currently contains package scaffolding and configuration. Endpoints, business logic, persistence, and AI integrations belong to later stages.

## Local setup

From the repository root, create the virtual environment with Python 3.14.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install . --group dev
.\.venv\Scripts\python.exe -m pip check
```

The `dev` group adds Pytest. To install the project with only production dependencies, run `.\.venv\Scripts\python.exe -m pip install .` from the same directory.

On macOS and Linux, use `python3.14 -m venv .venv` and run the pip commands with `.venv/bin/python`.

## Tool calling

The customer support endpoint uses the text-only provider contract and its existing system prompt.
When the orchestration layer enables tools for this endpoint, update the system prompt to describe
exactly which tools are available and what their results can establish. Order lookup currently uses
synthetic demonstration data.
