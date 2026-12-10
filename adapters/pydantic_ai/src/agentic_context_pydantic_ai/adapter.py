# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Pydantic AI adapter for agent-context-sdk.

One line of wiring per run: a Pydantic AI capability that adds the recall
tool, adds the conversation's context to the instructions, and ingests the
run's new messages when it finishes::

    adapter = PydanticAIAdapter(agent_id="support-bot")
    auth = ContextAuth(..., aid="support-bot", xid=end_user_id)

    result = await agent.run(
        "Where is my order?",
        message_history=history,
        capabilities=[adapter.capability("conv-123", auth=auth)],
    )
    ...
    await adapter.release(auth)   # when this user is done
    await adapter.close()         # at app shutdown

Or ingest a run yourself: ``await adapter.push("conv-123", result.new_messages(),
auth=auth)``. A stored history (``ModelMessagesTypeAdapter`` JSON or dicts)
maps the same way, for backfills.

The adapter holds no credentials: every Beacon call takes the end user's
``auth=``, exactly as on ``OpenAIAdapter`` (which carries the Beacon side).
Use the async entry points (``run``, ``run_stream``, ``iter``); ingestion
runs on your event loop.
"""
from __future__ import annotations

import functools
import importlib
import importlib.util
import json
import logging
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from agentic_context_openai.items_adapter import (
    RECALL_TOOL_DESCRIPTION,
    RECALL_TOOL_NAME,
    ContextFormatter,
    ItemsAdapterBase,
)

from agentic_context import Record
from agentic_context._connections import PerCallAuth

logger = logging.getLogger(__name__)

_SDK_MODULE = "pydantic_ai"
_SDK_INSTALL_HINT = "pip install pydantic-ai-slim"
# Pydantic AI marks the call that carries a structured result with this
# ``tool_kind``: it is the agent's answer, not a tool use.
_OUTPUT_TOOL_KIND = "output"


def _require_sdk(method: str) -> Any:
    try:
        return importlib.import_module(_SDK_MODULE)
    except ImportError as exc:
        raise ImportError(
            f"PydanticAIAdapter.{method}() needs Pydantic AI:\n\n    {_SDK_INSTALL_HINT}\n"
        ) from exc


def _iso(value: Any) -> str | None:
    if isinstance(value, datetime):
        return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).isoformat()
    return None


def _user_text(content: Any) -> str:
    """A user prompt as text: strings verbatim, media by reference."""
    if isinstance(content, str):
        return content
    parts = []
    for item in content or []:
        if isinstance(item, str):
            parts.append(item)
            continue
        kind = str(getattr(item, "kind", "file"))
        if kind == "cache-point":
            continue
        url = getattr(item, "url", None)
        if isinstance(url, str) and url and not url.startswith("data:"):
            parts.append(f"[{kind.removesuffix('-url')}: {url}]")
        else:
            parts.append(f"[{getattr(item, 'media_type', None) or kind}]")
    return "\n".join(parts)


def _args_text(part: Any) -> str:
    args = part.args
    if args is None:
        return "{}"
    if isinstance(args, str):
        return args
    return part.args_as_json_str() if hasattr(part, "args_as_json_str") else str(args)


def items_from_messages(messages: Sequence[Any]) -> tuple[list[dict[str, Any]], str | None]:
    """Pydantic AI ``ModelMessage``s → (Responses items, the run id).

    Ids come from each part's run id and position in its run (tool parts use
    the tool call id), so a stored history maps to the same ids as the live run.
    """
    position: dict[str, int] = {}
    items: list[dict[str, Any]] = []
    output_calls: set[str] = set()
    run_ids: list[str] = []
    texts: list[str] = []
    text_meta: dict[str, Any] = {}

    def flush() -> None:
        text = "".join(texts)
        if text.strip():
            items.append({"type": "message", "role": "assistant", "content": text, **text_meta})
        texts.clear()
        text_meta.clear()

    for message in messages:
        run_id = getattr(message, "run_id", None) or "run"
        if run_id not in run_ids:
            run_ids.append(run_id)
        when = _iso(getattr(message, "timestamp", None))
        is_response = getattr(message, "kind", None) == "response"
        for part in message.parts:
            index = position.get(run_id, 0)
            position[run_id] = index + 1
            item_id = f"{run_id}-{index}"
            kind = getattr(part, "part_kind", "")
            if is_response and kind == "text":
                if not texts:
                    text_meta.update(id=getattr(part, "id", None) or item_id, timestamp=when)
                texts.append(part.content or "")
                continue
            flush()
            if kind == "user-prompt":
                text = _user_text(part.content)
                if text:
                    items.append({"type": "message", "role": "user", "content": text, "id": item_id,
                                  "timestamp": _iso(part.timestamp) or when})
            elif kind == "thinking":
                if part.content:
                    items.append({"type": "reasoning", "content": part.content,
                                  "id": getattr(part, "id", None) or item_id, "timestamp": when})
            elif kind in ("tool-call", "builtin-tool-call"):
                call_id = part.tool_call_id or item_id
                if getattr(part, "tool_kind", None) == _OUTPUT_TOOL_KIND:
                    output_calls.add(call_id)
                    items.append({"type": "message", "role": "assistant", "content": _args_text(part),
                                  "id": call_id, "timestamp": when})
                else:
                    items.append({"type": "function_call", "call_id": call_id, "name": part.tool_name,
                                  "arguments": _args_text(part), "timestamp": when})
            elif kind in ("tool-return", "builtin-tool-return", "retry-prompt"):
                call_id = part.tool_call_id or item_id
                if getattr(part, "tool_kind", None) == _OUTPUT_TOOL_KIND or call_id in output_calls:
                    continue
                if kind == "retry-prompt":
                    if part.tool_name is None:  # output validation feedback, not a tool result
                        continue
                    output = part.model_response()
                else:
                    content = part.content
                    output = content if isinstance(content, str) else json.dumps(
                        content, default=str, separators=(",", ":"), ensure_ascii=False)
                items.append({"type": "function_call_output", "call_id": call_id, "output": output,
                              "timestamp": _iso(getattr(part, "timestamp", None)) or when})
            elif kind == "speech" and getattr(part, "transcript", None):
                items.append({"type": "message", "role": "assistant", "content": part.transcript,
                              "id": getattr(part, "id", None) or item_id, "timestamp": when})
            # System prompts, instructions, files, compaction and capability
            # bookkeeping carry no conversation content.
        flush()
    return items, (run_ids[-1] if run_ids else None)


def _as_messages(messages: Any) -> Sequence[Any]:
    """``ModelMessage``s as given; JSON text/bytes or dicts validated first."""
    if isinstance(messages, (str, bytes)):
        return _require_sdk("push").messages.ModelMessagesTypeAdapter.validate_json(messages)
    messages = list(messages or [])
    if messages and isinstance(messages[0], dict):
        return _require_sdk("push").messages.ModelMessagesTypeAdapter.validate_python(messages)
    return messages


@functools.cache
def _capability_class() -> type:
    capabilities = importlib.import_module("pydantic_ai.capabilities")

    @dataclass
    class AgentContextCapability(capabilities.AbstractCapability):
        """Recall tool, seeded instructions and run ingestion for one conversation."""

        adapter: Any = None
        session_id: str = ""
        auth: Any = None
        owner_id: str | None = None
        formatter: Any = None

        def get_toolset(self) -> Any:
            return self.adapter.toolset(self.session_id, owner_id=self.owner_id, auth=self.auth)

        def get_instructions(self) -> Any:
            return self.adapter.instructions(self.session_id, owner_id=self.owner_id, auth=self.auth,
                                             formatter=self.formatter)

        async def after_run(self, ctx: Any, *, result: Any) -> Any:
            try:
                await self.adapter.push(self.session_id, result.new_messages(),
                                        owner_id=self.owner_id, auth=self.auth)
            except Exception:  # ingestion is best-effort: never fail the run
                logger.warning(
                    "[PydanticAI] ingest failed [session=%s]", self.session_id[:8], exc_info=True)
            return result

    return AgentContextCapability


class PydanticAIAdapter(ItemsAdapterBase):
    """Pydantic AI adapter — one instance per process, serving N users and sessions.

    Holds no credentials: ``capability``, ``push``, ``toolset``,
    ``instructions``, ``get_context``, ... take the end user's ``auth=``
    (``ContextAuth`` / ``ApiKeyAuth`` with ``aid`` and ``xid``, or a
    signed-in ``UserContextAuth``). See :class:`ItemsAdapterBase` for the
    constructor options.
    """

    framework_name = "PydanticAI"

    def __init__(self, agent_id: str, **kwargs: Any) -> None:
        if importlib.util.find_spec(_SDK_MODULE) is None:
            warnings.warn(
                f"pydantic_ai is not installed. PydanticAIAdapter.capability() / toolset() "
                f"will fail until you install it:\n\n    {_SDK_INSTALL_HINT}\n\n"
                "push() of stored messages as dicts or JSON also needs it.",
                stacklevel=2,
            )
        super().__init__(agent_id, **kwargs)

    # ─── One-line wiring ──────────────────────────────────────────

    def capability(
        self,
        session_id: str,
        owner_id: str | None = None,
        *,
        auth: PerCallAuth | None = None,
        formatter: ContextFormatter | None = None,
    ) -> Any:
        """A Pydantic AI capability bound to one conversation and user.

        Pass it per run: ``agent.run(..., capabilities=[adapter.capability(sid, auth=auth)])``.
        """
        user = self.check_auth(auth)
        return _capability_class()(adapter=self, session_id=session_id, auth=user,
                                   owner_id=owner_id, formatter=formatter)

    async def run(
        self,
        agent: Any,
        user_prompt: Any = None,
        *,
        session_id: str,
        owner_id: str | None = None,
        auth: PerCallAuth | None = None,
        **run_kwargs: Any,
    ) -> Any:
        """``agent.run`` with :meth:`capability` added (``run_kwargs`` pass through)."""
        extra = list(run_kwargs.pop("capabilities", None) or [])
        capability = self.capability(session_id, owner_id, auth=auth)
        return await agent.run(user_prompt, capabilities=[*extra, capability], **run_kwargs)

    # ─── Primitives ───────────────────────────────────────────────

    def instructions(
        self,
        session_id: str,
        owner_id: str | None = None,
        *,
        auth: PerCallAuth | None = None,
        formatter: ContextFormatter | None = None,
    ) -> Any:
        """Dynamic instructions with the conversation's context ("" in manual
        mode). Pass as ``agent.run(..., instructions=...)``."""
        user = self.check_auth(auth)
        adapter = self

        async def agent_context() -> str:
            return await adapter.seeded_context(session_id, owner_id, user, formatter)

        return agent_context

    def toolset(self, session_id: str, owner_id: str | None = None, *,
                auth: PerCallAuth | None = None) -> Any:
        """A ``FunctionToolset`` holding :meth:`recall_tool`."""
        return _require_sdk("toolset").FunctionToolset([self.recall_tool(session_id, owner_id, auth=auth)])

    def recall_tool(self, session_id: str, owner_id: str | None = None, *,
                    auth: PerCallAuth | None = None) -> Any:
        """``recall_customer_context`` as a Pydantic AI ``Tool``, bound to one
        conversation and user so the model never passes a customer id."""
        sdk = _require_sdk("recall_tool")
        user = self.check_auth(auth)
        adapter = self

        async def recall_customer_context(topic: str = "") -> str:
            return await adapter.recall(session_id, owner_id, user, topic)

        return sdk.Tool(recall_customer_context, name=RECALL_TOOL_NAME, description=RECALL_TOOL_DESCRIPTION)

    # ─── Ingestion ────────────────────────────────────────────────

    def snapshot(
        self,
        session_id: str,
        messages: Any = None,
        *,
        owner_id: str | None = None,
        interaction_id: str | None = None,
    ) -> list[Record]:
        """Records for ``ModelMessage``s (or their JSON / dicts). Pure."""
        items, run_id = items_from_messages(_as_messages(messages))
        return self.snapshot_items(session_id, items, owner_id=owner_id,
                                   interaction_id=interaction_id or run_id)

    async def push(
        self,
        session_id: str,
        messages: Any,
        *,
        owner_id: str | None = None,
        interaction_id: str | None = None,
        auth: PerCallAuth | None = None,
    ) -> None:
        """Post messages: one run's ``result.new_messages()`` per turn, or a
        stored history once (a re-push writes again: nothing is deduped)."""
        items, run_id = items_from_messages(_as_messages(messages))
        await self.push_items(session_id, items, owner_id=owner_id,
                              interaction_id=interaction_id or run_id, auth=auth)


__all__ = ["PydanticAIAdapter", "items_from_messages"]
