# Repository Guidelines

## Project Structure & Module Organization
- `main.py`: minimal mock agent flow demonstrating planner and researcher roles plus tool invocation.
- `pyproject.toml` and `uv.lock`: uv-managed dependencies (Python >= 3.12, OpenAI SDK). Keep new modules under `pilot_openai_agent_sdk/` when expanding; mirror tests in `tests/`.
- `README.md`: reserved for high-level overview; update when features change.

## Build, Test, and Development Commands
- `uv sync` installs locked dependencies into a local virtual env.
- `uv run python main.py` runs the demonstration conversation end-to-end using the mocked session.
- `uv run python -m pip install -e .` enables editable installs while iterating on SDK code.
- `uv run python -m pytest` (add `-k` or `-m` selectors as needed) executes the test suite once tests exist.

## Coding Style & Naming Conventions
- Target Python 3.12 features (pattern matching, annotations). Use 4-space indentation, snake_case for functions, PascalCase for classes, and SCREAMING_SNAKE_CASE constants.
- Keep agent instruction strings concise and actionable; co-locate tool definitions beside the agents that consume them.
- Type annotate public functions and tool signatures; prefer dataclasses or Protocols when agent state grows.

## Testing Guidelines
- Place unit tests in `tests/` mirroring the `pilot_openai_agent_sdk` package path, e.g., `tests/test_session.py`.
- Use `pytest` fixtures to mock external OpenAI calls; rely on VCR-like responses when hitting real APIs.
- Aim for >85% coverage on agent orchestration modules and 100% on pure helpers; document any exclusions in `tests/README.md`.

## Commit & Pull Request Guidelines
- Use present-tense, Conventional Commit prefixes (e.g., `feat: add planner escalation policy`) to clarify intent.
- Reference issue IDs where available and describe agent behavior changes plus test impact in the PR body.
- Include before/after transcripts or CLI output when modifying planner flows; attach screenshots for UI consumers.

## Agent-Specific Notes
- Keep mock tools deterministic so transcripts remain stable in docs.
- Document real API credentials via `.env.example`; never commit secrets. Use `AgentSession` diagrams in PRs for complex handoffs.
