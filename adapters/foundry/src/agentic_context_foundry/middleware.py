# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Microsoft Agent Framework middleware that records a turn as Beacon Records.

``agent.run()`` is the turn boundary (returns once after the tool loop); ingest
is triggered there, not here. These hooks only capture:

- ``_ChatMiddleware`` — per LLM call; ``text_reasoning`` and assistant text
  sent with a tool call as ``agent_reasoning`` Traces, the final reply as an
  ``agent_response``. Skips streaming so it never consumes a ResponseStream.
- Pass both middlewares one ``records`` list so a turn's records stay in the
  order they happened (reasoning, tool_call, tool_result, … reply).
- ``_FunctionMiddleware`` — per tool call; ``tool_call`` before ``call_next``,
  ``tool_result`` after (name + args / result).

Session ids are caller-supplied ``AgentSession``s on the adapter. When MAF does
not expose a tool_call_id, tool ``event_id``s are derived from session/turn/name.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from agent_framework import ChatMiddleware, FunctionMiddleware

from .transformer import RecordTransformer, as_dict, is_tool_call

logger = logging.getLogger(__name__)


class _ChatMiddleware(ChatMiddleware):
    """Capture assistant text / reasoning from a non-streaming chat result.

    Streaming turns are recorded from ``AgentResponseUpdate`` in ``stream()``
    so this class does not iterate (or consume) a ResponseStream.
    """

    def __init__(
        self, transformer: RecordTransformer, session_id: str, interaction_id: str,
        records: list[Any] | None = None,
    ) -> None:
        self._transformer = transformer
        self._session_id = session_id
        self._interaction_id = interaction_id
        self.records: list[Any] = [] if records is None else records
        self._steps = 0

    def _reasoning(self, text: str) -> Any:
        # One id per reasoning record, so _dedupe keeps every step of the turn.
        self._steps += 1
        return self._transformer.agent_reasoning(
            text, self._session_id, self._interaction_id,
            event_id=f"{self._interaction_id}-reasoning-{self._steps}",
        )

    async def process(self, context: Any, call_next: Any) -> None:
        await call_next()
        if getattr(context, "stream", False):
            return
        try:
            self._capture(getattr(context, "result", None))
        except Exception:
            logger.exception("[Foundry] chat middleware capture failed")

    def _capture(self, result: Any) -> None:
        if result is None:
            return
        finish_tool = "tool" in (getattr(result, "finish_reason", None) or "").lower()
        texts: list[str] = []
        for message in getattr(result, "messages", None) or []:
            contents = getattr(message, "contents", None) or []
            # Text sent with a tool call is reasoning. Some clients report
            # finish_reason="stop" with tool calls, so check the contents too.
            tool_step = finish_tool or any(is_tool_call(c) for c in contents)
            for content in contents:
                kind = getattr(content, "type", None)
                if kind == "text_reasoning":
                    self.records.append(self._reasoning(content.text or ""))
                elif kind == "text" and getattr(content, "text", None):
                    # One record per text content, as from_message makes, so
                    # collect_turn_records can match it against the response.
                    if tool_step:
                        self.records.append(self._reasoning(content.text))
                    else:
                        texts.append(content.text)
        joined = "\n".join(texts)
        if joined:
            self.records.append(
                self._transformer.agent_response(
                    joined, self._session_id, self._interaction_id,
                )
            )


def _resolve_call_id(context: Any, interaction_id: str, name: str, n: int) -> str:
    call_id = getattr(context, "call_id", None)
    if call_id:
        return str(call_id)
    function_call = getattr(context, "function_call", None)
    call_id = getattr(function_call, "call_id", None) if function_call is not None else None
    if call_id:
        return str(call_id)
    metadata = getattr(context, "metadata", None) or {}
    if isinstance(metadata, dict) and metadata.get("call_id"):
        return str(metadata["call_id"])
    return f"{interaction_id}-{name}-{n}"


class _FunctionMiddleware(FunctionMiddleware):
    """Emit tool_call before the function runs and tool_result after."""

    def __init__(
        self, transformer: RecordTransformer, session_id: str, interaction_id: str,
        records: list[Any] | None = None,
    ) -> None:
        self._transformer = transformer
        self._session_id = session_id
        self._interaction_id = interaction_id
        self.records: list[Any] = [] if records is None else records

    async def process(self, context: Any, call_next: Any) -> None:
        function = getattr(context, "function", None)
        name = getattr(function, "name", None) or "unknown"
        call_id = _resolve_call_id(
            context, self._interaction_id, name, len(self.records),
        )
        try:
            self.records.append(
                self._transformer.tool_call(
                    call_id,
                    name,
                    as_dict(getattr(context, "arguments", None)),
                    self._session_id,
                    self._interaction_id,
                )
            )
        except Exception:
            logger.exception("[Foundry] function middleware tool_call capture failed")
        await call_next()
        try:
            self.records.append(
                self._transformer.tool_result(
                    call_id,
                    _result_text(getattr(context, "result", None)),
                    self._session_id,
                    self._interaction_id,
                )
            )
        except Exception:
            logger.exception("[Foundry] function middleware tool_result capture failed")

def _result_text(result: Any) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        parts: list[str] = []
        for item in result:
            text = getattr(item, "text", None)
            if text:
                parts.append(str(text))
                continue
            nested = getattr(item, "result", None)
            if nested is not None:
                parts.append(str(nested))
            elif item is None:
                parts.append("")
            elif isinstance(item, str):
                parts.append(item)
            else:
                parts.append(json.dumps(item, default=str, skipkeys=True))
        return "\n".join(parts)
    return json.dumps(result, default=str, skipkeys=True)