# Pilot OpenAI Agent SDK Demo

A small demo that runs a planner → researcher → critique workflow over OpenAI's API using the `openai-agents` library. Output is streamed with readable prefixes and, when configured, traced to Langfuse for per-call observability.

## Environment
- `OPENAI_API_KEY` must be set to a valid key before running the demo.
- Optional Langfuse tracing requires `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`; set `LANGFUSE_HOST` if you self-host Langfuse.

## Usage
1. `uv sync` (once) to create the local virtual env.
2. `uv run python main.py` executes the scripted conversation; pass a custom question as CLI args.

When Langfuse keys are present the demo creates a trace per run and emits spans/events for each agent message, tool call, and critique verdict. OpenAI SDK calls are instrumented automatically where supported.
