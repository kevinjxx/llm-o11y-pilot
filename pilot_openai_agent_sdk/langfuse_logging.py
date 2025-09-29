from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence, TYPE_CHECKING

LangfuseType: type[Any] | None

try:  # pragma: no cover - optional dependency at runtime
    from langfuse import Langfuse as LangfuseType  # type: ignore
except ImportError:  # pragma: no cover - handled gracefully
    LangfuseType = None  # type: ignore[assignment]

if TYPE_CHECKING:  # pragma: no cover - typing only
    from langfuse import Observation


def _try_instrument_openai() -> None:
    """Best-effort OpenAI instrumentation so Langfuse captures raw requests."""
    try:  # pragma: no cover - optional instrumentation
        from langfuse.openai import instrument_openai  # type: ignore
    except ImportError:  # pragma: no cover - fallback names
        try:
            from langfuse.openai.instrumentation import (  # type: ignore
                LangfuseOpenAIInstrumentor,
            )
        except ImportError:
            return
        try:
            LangfuseOpenAIInstrumentor().instrument()
        except Exception:
            return
    else:
        try:
            instrument_openai()
        except Exception:
            return


@dataclass
class ObservationContext:
    """Book-keeping so we can attach spans under the same trace."""

    run_id: Optional[str]


class LangfuseRunLogger:
    """Wraps Langfuse instrumentation for the demo run."""

    def __init__(self, user_question: str) -> None:
        self._client: Optional[LangfuseType] = None
        self._trace: Any = None
        self._trace_id: Optional[str] = None
        self._enabled: bool = False
        self._user_question = user_question

        if LangfuseType is None:
            return

        if not (
            os.getenv("LANGFUSE_PUBLIC_KEY")
            and os.getenv("LANGFUSE_SECRET_KEY")
        ):
            return

        try:
            client = LangfuseType()
        except Exception:
            return

        trace_id = str(uuid.uuid4())
        trace = self._create_trace(client, trace_id, user_question)
        if trace is None:
            return

        resolved_trace_id = self._extract_id(trace)
        if not resolved_trace_id:
            return

        self._client = client
        self._trace = trace
        self._trace_id = resolved_trace_id
        self._enabled = True

        _try_instrument_openai()

    @property
    def enabled(self) -> bool:
        return self._enabled

    def start_agent_run(
        self,
        agent_name: str,
        phase: Optional[str],
        prompt: str,
    ) -> ObservationContext:
        if not self._enabled or not self._client or not self._trace_id:
            return ObservationContext(run_id=None)

        run_name = f"{agent_name} run"
        if phase:
            run_name = f"{run_name} ({phase})"

        span = self._create_span(
            name=run_name,
            trace_id=self._trace_id,
            input=prompt,
            metadata={
                "agent": agent_name,
                "phase": phase or "initial",
            },
        )

        run_id = self._extract_id(span)
        return ObservationContext(run_id=run_id)

    def log_agent_message(
        self,
        agent_name: str,
        content: str,
        context: ObservationContext,
    ) -> None:
        self._log_event(
            name="agent-message",
            metadata={
                "agent": agent_name,
                "message": content,
            },
            context=context,
        )

    def log_tool_call(
        self,
        agent_name: str,
        tool_name: str,
        arguments_preview: str,
        context: ObservationContext,
    ) -> None:
        self._log_event(
            name="tool-call",
            metadata={
                "agent": agent_name,
                "tool": tool_name,
                "arguments": arguments_preview,
            },
            context=context,
        )

    def log_tool_result(
        self,
        tool_name: str,
        output: str,
        context: ObservationContext,
    ) -> None:
        self._log_event(
            name="tool-result",
            metadata={
                "tool": tool_name,
                "output": output,
            },
            context=context,
        )

    def log_handoff(
        self,
        source: str,
        target: str,
        context: ObservationContext,
    ) -> None:
        self._log_event(
            name="handoff",
            metadata={
                "source": source,
                "target": target,
            },
            context=context,
        )

    def log_draft(self, draft: str, attempt: int) -> None:
        self._log_event(
            name="draft-response",
            metadata={
                "attempt": attempt,
                "draft": draft,
            },
        )

    def log_critique(self, verdict: str, attempt: int) -> None:
        self._log_event(
            name="critique-verdict",
            metadata={
                "attempt": attempt,
                "verdict": verdict,
            },
        )

    def finalize(self, final_message: str, verdict: Optional[str]) -> None:
        if not self._enabled or not self._trace_id:
            return

        if self._trace and hasattr(self._trace, "end"):
            try:
                self._trace.end(
                    output=final_message,
                    metadata={"verdict": verdict} if verdict else None,
                )
                self._flush()
                return
            except Exception:
                pass

        if self._trace and hasattr(self._trace, "update"):
            try:
                if verdict:
                    self._trace.update(
                        output=final_message,
                        metadata={"verdict": verdict},
                    )
                else:
                    self._trace.update(output=final_message)
                self._flush()
                return
            except Exception:
                pass

        payload: dict[str, Any] = {
            "id": self._trace_id,
            "output": final_message,
        }
        if verdict:
            payload["metadata"] = {"verdict": verdict}

        self._call_with_fallbacks(
            payload,
            optional_keys=("metadata",),
            candidate_paths=[
                ("update_trace",),
                ("trace", "update"),
                ("traces", "update"),
                ("traces", "end"),
            ],
        )

        self._flush()

    def _log_event(
        self,
        name: str,
        metadata: Mapping[str, Any],
        context: Optional[ObservationContext] = None,
    ) -> None:
        if not self._enabled or not self._client or not self._trace_id:
            return

        parent_id = context.run_id if context else None

        payload: dict[str, Any] = {
            "name": name,
            "trace_id": self._trace_id,
            "metadata": dict(metadata),
        }
        if parent_id:
            payload["parent_observation_id"] = parent_id

        self._call_with_fallbacks(
            payload,
            optional_keys=("metadata", "parent_observation_id"),
            candidate_paths=[
                ("event",),
                ("create_event",),
                ("events", "create"),
            ],
        )

    # ------------------------------------------------------------------
    # Langfuse compatibility helpers
    # ------------------------------------------------------------------

    def _create_trace(
        self,
        client: LangfuseType,
        trace_id: str,
        user_question: str,
    ) -> Any | None:
        payload = {
            "id": trace_id,
            "name": "demo-session",
            "input": user_question,
            "metadata": {"app": "pilot-openai-agent-sdk"},
        }

        return self._call_with_fallbacks(
            payload,
            optional_keys=("metadata", "input"),
            root=client,
            candidate_paths=[
                ("trace",),
                ("trace", "create"),
                ("create_trace",),
                ("trace_create",),
                ("traces", "create"),
            ],
        )

    def _create_span(self, **payload: Any) -> Any | None:
        return self._call_with_fallbacks(
            payload,
            optional_keys=("metadata", "input"),
            candidate_paths=[
                ("span",),
                ("create_span",),
                ("span", "create"),
                ("spans", "create"),
            ],
        )

    def _flush(self) -> None:
        if not self._client:
            return
        try:
            self._client.flush()
        except Exception:
            return

    def _call_with_fallbacks(
        self,
        payload: Mapping[str, Any],
        *,
        optional_keys: Iterable[str] = (),
        root: Any | None = None,
        candidate_paths: Sequence[Sequence[str]] = (),
    ) -> Any | None:
        if root is None:
            root = self._client
        if root is None:
            return None

        for path in candidate_paths:
            fn = self._resolve_callable(root, path)
            if fn is None:
                continue
            result = self._invoke_with_optional(fn, dict(payload), optional_keys)
            if result is not None:
                return result
        return None

    @staticmethod
    def _resolve_callable(root: Any, path: Sequence[str]) -> Optional[Any]:
        target = root
        for attr in path[:-1]:
            target = getattr(target, attr, None)
            if target is None:
                return None
        fn = getattr(target, path[-1], None)
        return fn if callable(fn) else None

    @staticmethod
    def _invoke_with_optional(
        fn: Any,
        payload: dict[str, Any],
        optional_keys: Iterable[str],
    ) -> Any | None:
        optional = list(optional_keys)
        attempts = [payload]
        for i in range(len(optional)):
            trimmed = {
                key: value
                for key, value in payload.items()
                if key not in optional[: i + 1]
            }
            attempts.append(trimmed)

        for attempt_payload in attempts:
            try:
                return fn(**attempt_payload)
            except TypeError:
                continue
            except Exception:
                return None
        return None

    @staticmethod
    def _extract_id(obj: Any) -> Optional[str]:
        if obj is None:
            return None
        if isinstance(obj, Mapping) and "id" in obj:
            return str(obj["id"])
        possible_id = getattr(obj, "id", None)
        return str(possible_id) if possible_id is not None else None
