from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Final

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
)
from agents.extensions.handoff_prompt import prompt_with_handoff_instructions
from langfuse import get_client
import logfire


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
        "Set the OPENAI_API_KEY environment variable to run this demo.",
        file=sys.stderr,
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
                        phase_label("TOOL RESULT", phase),
                        f"{tool_name}: {item.output}",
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
            # langfuse_logger.finalize(
            #     final_message="(No final response — check the trace.)",
            #     verdict=None,
            # )
            return

        draft_response = final_output.strip()
        emit(phase_label("DRAFT", phase), draft_response)
        # langfuse_logger.log_draft(draft_response, attempt)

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
        # if verdict:
        # langfuse_logger.log_critique(verdict, attempt)
        approved = verdict.casefold().startswith("approved") if verdict else False

        if approved:
            emit("FINAL", draft_response)
            # langfuse_logger.finalize(draft_response, verdict)
            return

        if attempt == MAX_REVISION_ATTEMPTS:
            emit(
                "FINAL",
                f"(Withheld after critique: {verdict or 'See Critique feedback.'})",
            )
            # langfuse_logger.finalize(
            #     final_message=f"(Withheld after critique: {verdict or 'See Critique feedback.'})",
            #     verdict=verdict or None,
            # )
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
        # langfuse_client.flush()


def main() -> None:
    # logfire.configure(
    #     service_name="my_agent_service",
    #     send_to_logfire=False,
    # )
    # This method automatically patches the OpenAI Agents SDK to send logs via OTLP to Langfuse.
    # logfire.instrument_openai_agents()
    # langfuse = get_client()

    # Verify connection
    # if langfuse.auth_check():
    #     print("Langfuse client is authenticated and ready!")
    # else:
    #     print("Authentication failed. Please check your credentials and host.")

    question = " ".join(sys.argv[1:]).strip() or DEMO_QUESTION
    asyncio.run(run_demo(question))


if __name__ == "__main__":
    main()
