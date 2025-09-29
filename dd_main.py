from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Final

# --- OpenAI Agents SDK ---
from agents import (
    Agent,
    AgentUpdatedStreamEvent,
    HandoffOutputItem,
    ItemHelpers,
    MessageOutputItem,
    RunItemStreamEvent,
    ToolCallItem,
    ToolCallOutputItem,
    Runner,
    function_tool,
    add_trace_processor,  # <-- add this
)
from agents.extensions.handoff_prompt import prompt_with_handoff_instructions

# Tracing processor interface (lightweight hook point)
from agents.tracing.processor_interface import TracingProcessor  # <-- add this

# --- Existing observability you already have ---
from langfuse import get_client
import logfire

# --- Datadog APM (ddtrace) ---
from ddtrace import tracer, config as ddconfig

# If you want to be explicit about service/env/version here (env vars also work):
ddconfig.service = os.getenv("DD_SERVICE", ddconfig.service or "my_agent_service")
ddconfig.env = os.getenv("DD_ENV", ddconfig.env or "dev")
ddconfig.version = os.getenv("DD_VERSION", ddconfig.version or "0.1.0")


# =============================================================================
# Datadog Trace Processor for OpenAI Agents SDK
# =============================================================================
class DatadogProcessor(TracingProcessor):
    """
    Mirrors Agents SDK traces/spans into Datadog APM.

    Notes:
    - We create a Datadog root span at `on_trace_start`, then attach child spans
      for agent runs, tool calls, generations, guardrails, and handoffs.
    - By default we *exclude* raw prompts/outputs to avoid leaking PII. Toggle
      with AGENTS_TRACE_INCLUDE_SENSITIVE=true if you need them (not recommended).
    """

    def __init__(self, service: str | None = None):
        self._live: dict[str, any] = {}  # span_id -> ddtrace.Span
        self._roots: dict[str, any] = {}  # trace_id -> ddtrace.Span
        self._service = service or os.getenv("DD_SERVICE", "my_agent_service")
        self._include_sensitive = (
            os.getenv("AGENTS_TRACE_INCLUDE_SENSITIVE", "false").lower() == "true"
        )

    # -------- helpers --------
    def _span_name(self, span) -> str:
        # Map Agents SDK span types to Datadog-friendly names
        sd = getattr(span, "span_data", None)
        stype = getattr(sd, "type", None) if sd else None
        return {
            "agent": "agent.run",
            "generation": "llm.generation",
            "function": "agent.tool",
            "guardrail": "agent.guardrail",
            "handoff": "agent.handoff",
            "response": "agent.response",
            "transcription": "stt",
            "speech": "tts",
        }.get(stype or "custom", "agent.custom")

    def _safe_dump(self, data: dict) -> str:
        try:
            return json.dumps(data, ensure_ascii=False)
        except Exception:
            return "{}"

    # -------- TracingProcessor interface --------
    def on_trace_start(self, trace) -> None:
        root = tracer.start_span("agent.workflow", service=self._service)
        # Common, non-sensitive attributes
        if getattr(trace, "workflow_name", None):
            root.set_tag("workflow.name", trace.workflow_name)
        if getattr(trace, "group_id", None):
            root.set_tag("workflow.group_id", trace.group_id)
        # Keep for parentage
        self._roots[str(trace.trace_id)] = root

    def on_span_start(self, span) -> None:
        parent = self._live.get(str(span.parent_id)) or self._roots.get(
            str(span.trace_id)
        )
        dd = tracer.start_span(self._span_name(span), child_of=parent)

        # Basic correlation
        dd.set_tag("agents.trace_id", getattr(span, "trace_id", ""))
        dd.set_tag("agents.span_id", getattr(span, "span_id", ""))

        # Attach useful (and safe) metadata from span_data
        sd = getattr(span, "span_data", None)
        if sd:
            exported = {}
            # Many span_data objects implement export(); fall back to __dict__ if needed
            try:
                exported = sd.export()  # type: ignore[attr-defined]
            except Exception:
                exported = getattr(sd, "__dict__", {}) or {}

            # redact prompt/response by default
            if not self._include_sensitive:
                for k in ("input", "output", "prompt", "response", "messages"):
                    exported.pop(k, None)

            # Common fields if present
            agent_name = getattr(sd, "agent_name", None) or getattr(sd, "name", None)
            model = getattr(sd, "model", None)
            stype = getattr(sd, "type", None)

            if agent_name:
                dd.set_tag("agent.name", agent_name)
            if model:
                dd.set_tag("llm.model", model)
            if stype:
                dd.set_tag("agents.span_type", stype)

            # Token usage → numeric span metrics (works well in Datadog trace analytics)
            usage = getattr(sd, "usage", None)
            if isinstance(usage, dict):
                for k, v in usage.items():
                    try:
                        dd.set_metric(f"llm.usage.{k}", float(v))
                    except Exception:
                        pass

            # Attach the remaining sanitized payload
            dd.set_tag("agents.span_data", self._safe_dump(exported))

        self._live[str(span.span_id)] = dd

    def on_span_end(self, span) -> None:
        dd = self._live.pop(str(span.span_id), None)
        if dd:
            dd.finish()

    def on_trace_end(self, trace) -> None:
        root = self._roots.pop(str(trace.trace_id), None)
        if root:
            root.finish()

    # Optional
    def shutdown(self) -> None:  # noqa: D401
        # ddtrace flushes on process exit; nothing special required here
        pass

    def force_flush(self) -> None:
        pass


RETURN_POLICY_SNIPPET: Final[str] = (
    "Standard returns within 30 days if unopened. "
    "Keyboards count as electronics; opened electronics have 14 days."
)
"""Deterministic snippet returned by the kb_search tool."""

DEMO_QUESTION: Final[str] = "Can I return a wireless keyboard bought 20 days ago?"
MAX_REVISION_ATTEMPTS: Final[int] = 5


@function_tool
def kb_search(query: str) -> str:
    """Mock knowledge base search for return policy details."""
    return RETURN_POLICY_SNIPPET


researcher_agent = Agent(
    name="Researcher",
    instructions="Use kb_search to gather concrete return policy facts. Reply with short bullets.",
    model="gpt-4o-mini",
    tools=[kb_search],
    handoff_description="Policy specialist with KB access.",
)

critique_agent = Agent(
    name="Critique",
    instructions=(
        "You receive a customer question and the assistant's draft reply."
        " Respond with `APPROVED` if the draft is correct, safe, and complete."
        " Otherwise respond `REVISE: <issue>` explaining what must change."
    ),
    model="gpt-4o",
    handoff_description="Quality reviewer ensuring accurate, policy-aligned replies.",
)

planner_agent = Agent(
    name="Planner",
    instructions=prompt_with_handoff_instructions(
        "Answer customer return questions. Handoff to Researcher when you need exact policy "
        "details, then write the final reply."
    ),
    model="gpt-4o",
    handoffs=[researcher_agent],
)


def ensure_openai_api_key() -> None:
    """Exit early with a helpful message if no API key is configured."""
    if os.getenv("OPENAI_API_KEY"):
        return
    print(
        "Set the OPENAI_API_KEY environment variable to run this demo.", file=sys.stderr
    )
    sys.exit(1)


async def run_demo(user_question: str) -> None:
    """Execute the demo workflow and stream notable agent events."""
    ensure_openai_api_key()

    def emit(prefix: str, message: str) -> None:
        print(f"[{prefix}] {message}")

    def phase_label(label: str, phase: str | None) -> str:
        return f"{phase} {label}" if phase else label

    async def stream_agent_run(
        agent: Agent, input_payload: str, phase: str | None = None
    ) -> str | None:
        tool_call_labels: dict[str, str] = {}
        stream_result = Runner.run_streamed(agent, input=input_payload)

        async for event in stream_result.stream_events():
            if isinstance(event, AgentUpdatedStreamEvent):
                emit(
                    phase_label("RUNNER", phase), f"Switching to {event.new_agent.name}"
                )
                continue

            if isinstance(event, RunItemStreamEvent):
                item = event.item

                if isinstance(item, MessageOutputItem):
                    text = ItemHelpers.text_message_output(item).strip()
                    if text:
                        emit(item.agent.name, text)

                elif isinstance(item, ToolCallItem):
                    call_id = getattr(item.raw_item, "call_id", None)
                    tool_name = getattr(
                        item.raw_item, "name", getattr(item.raw_item, "type", "tool")
                    )

                    if call_id:
                        tool_call_labels[str(call_id)] = str(tool_name)

                    arguments = getattr(item.raw_item, "arguments", None)
                    arg_preview = ""
                    if isinstance(arguments, str) and arguments:
                        try:
                            parsed_args = json.loads(arguments)
                            if isinstance(parsed_args, dict):
                                arg_preview = ", ".join(
                                    f"{key}={value}"
                                    for key, value in parsed_args.items()
                                )
                        except json.JSONDecodeError:
                            arg_preview = arguments

                    details = f" with {arg_preview}" if arg_preview else ""
                    emit(
                        phase_label("TOOL CALL", phase),
                        f"{item.agent.name} → `{tool_name}`{details}",
                    )

                elif isinstance(item, ToolCallOutputItem):
                    call_id = getattr(item.raw_item, "call_id", None)
                    tool_name = tool_call_labels.get(str(call_id), "tool")
                    emit(
                        phase_label("TOOL RESULT", phase), f"{tool_name}: {item.output}"
                    )

                elif isinstance(item, HandoffOutputItem):
                    emit(
                        phase_label("HANDOFF", phase),
                        f"{item.source_agent.name} → {item.target_agent.name}",
                    )

        return stream_result.final_output

    emit("USER", user_question)
    print()

    pending_prompt = user_question

    for attempt in range(1, MAX_REVISION_ATTEMPTS + 1):
        phase = None if attempt == 1 else f"REVISION {attempt}"
        final_output = await stream_agent_run(
            planner_agent, pending_prompt, phase=phase
        )

        print()

        if not isinstance(final_output, str) or not final_output.strip():
            emit("FINAL", "(No final response — check the trace.)")
            return

        draft_response = final_output.strip()
        emit(phase_label("DRAFT", phase), draft_response)

        critique_phase = "CRITIQUE" if attempt == 1 else f"CRITIQUE {attempt}"
        critique_input = (
            "User question:\n"
            f"{user_question}\n\n"
            "Assistant draft reply:\n"
            f"{draft_response}\n\n"
            "Determine whether the reply fully and accurately answers the user."
        )

        print()

        critique_output = await stream_agent_run(
            critique_agent, critique_input, phase=critique_phase
        )
        verdict = (critique_output or "").strip()
        approved = verdict.casefold().startswith("approved") if verdict else False

        if approved:
            emit("FINAL", draft_response)
            return

        if attempt == MAX_REVISION_ATTEMPTS:
            emit(
                "FINAL",
                f"(Withheld after critique: {verdict or 'See Critique feedback.'})",
            )
            return

        emit(
            "REVIEW",
            "Critique requested a revision; returning draft and feedback to Planner.",
        )
        pending_prompt = (
            "Original customer question:\n"
            f"{user_question}\n\n"
            "Previous draft reply:\n"
            f"{draft_response}\n\n"
            "Critique feedback:\n"
            f"{verdict or 'No critique details available.'}\n\n"
            "Revise the reply so it addresses every critique point while staying accurate and concise."
            " Return only the improved customer-facing message."
        )
        print()


def main() -> None:
    # Your existing setup (Langfuse + Logfire)
    logfire.configure(service_name="my_agent_service", send_to_logfire=False)
    logfire.instrument_openai_agents()
    langfuse = get_client()

    # ---- Register Datadog processor *before* running the workflow ----
    add_trace_processor(
        DatadogProcessor(service=os.getenv("DD_SERVICE", "my_agent_service"))
    )

    # Verify Langfuse (unchanged)
    if langfuse.auth_check():
        print("Langfuse client is authenticated and ready!")
    else:
        print("Authentication failed. Please check your credentials and host.")

    question = " ".join(sys.argv[1:]).strip() or DEMO_QUESTION
    asyncio.run(run_demo(question))

    # Optional: flush ddtrace explicitly on exit (generally not required)
    try:
        from ddtrace import shutdown as dd_shutdown

        dd_shutdown()
    except Exception:
        pass


if __name__ == "__main__":
    main()
