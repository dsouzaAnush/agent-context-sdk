# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Microsoft Semantic Kernel adapter for agent-context-sdk.

One call per turn for SK agents (``ChatCompletionAgent``, ``AzureAIAgent``,
``OpenAIAssistantAgent``, ... — anything with ``invoke``)::

    adapter = SemanticKernelAdapter(agent_id="support-bot")
    auth = ContextAuth(..., aid="support-bot", xid=end_user_id)

    response = await adapter.run(agent, "Where is my order?",
                                 session_id="conv-123", thread=thread, auth=auth)
    thread = response.thread
    ...
    await adapter.release(auth)   # when this user is done
    await adapter.close()         # at app shutdown

``run()`` invokes a copy of the agent whose kernel carries the
``agent_context`` plugin (``recall_customer_context``) and whose instructions
carry the conversation's context, collects the turn (your message, each
function call and result via ``on_intermediate_message``, the answer) and
posts it: one POST per turn.

Kernel-only apps (a chat service with auto function calling, no agent) add
:meth:`plugin` to their kernel and push the turn from the ``ChatHistory``::

    kernel.add_plugin(adapter.plugin("conv-123", auth=auth))
    start = len(history.messages)
    ...
    await adapter.push_chat_history("conv-123", history, start=start, auth=auth)

The adapter holds no credentials: every Beacon call takes the end user's
``auth=``, exactly as on ``OpenAIAdapter`` (which carries the Beacon side).
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import uuid
import warnings
from collections.abc import Sequence
from typing import Annotated, Any

from agentic_context import Record
from agentic_context._connections import PerCallAuth
from agentic_context_openai.items_adapter import (
    RECALL_TOOL_DESCRIPTION,
    RECALL_TOOL_NAME,
    RECALL_TOPIC_DESCRIPTION,
    ContextFormatter,
    ItemsAdapterBase,
)

PLUGIN_NAME = "agent_context"

_SDK_MODULE = "semantic_kernel"
_SDK_INSTALL_HINT = "pip install semantic-kernel"


def _sdk(method: str, module: str = _SDK_MODULE) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ImportError(
            f"SemanticKernelAdapter.{method}() needs Semantic Kernel:\n\n    {_SDK_INSTALL_HINT}\n"
        ) from exc


def _role(message: Any) -> str:
    role = getattr(message, "role", "")
    return str(getattr(role, "value", role))


def _item_kind(item: Any) -> str:
    """``TextContent`` → ``"text"``, ``FunctionCallContent`` → ``"function_call"``, ..."""
    name = type(item).__name__.removeprefix("Streaming").removesuffix("Content")
    return "".join(f"_{c.lower()}" if c.isupper() else c for c in name).lstrip("_")


def _to_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str, separators=(",", ":"), ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


def _arguments_text(arguments: Any) -> str:
    if arguments is None:
        return "{}"
    if isinstance(arguments, str):
        return arguments
    return _to_text(dict(arguments))


def _media_ref(item: Any) -> str:
    uri = getattr(item, "uri", None) or getattr(item, "file_id", None)
    kind = _item_kind(item)
    return f"[{kind}: {uri}]" if uri else f"[{kind}]"


def _escape_template(text: str) -> str:
    """Context goes into an SK prompt template, where ``{{`` would open a block."""
    return text.replace("{{", "{ {").replace("}}", "} }")


def items_from_messages(messages: Sequence[Any], *, id_prefix: str, offset: int = 0) -> list[dict[str, Any]]:
    """SK ``ChatMessageContent``s → Responses items, in order.

    Text, function calls, function results and reasoning are kept; system and
    developer messages are skipped. Items without a call id get
    ``{id_prefix}-{offset + index}``.
    """
    items: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        message_id = f"{id_prefix}-{offset + index}"
        role = _role(message)
        if role in ("system", "developer"):
            continue
        texts: list[str] = []
        for item in getattr(message, "items", None) or []:
            kind = _item_kind(item)
            if kind == "text":
                texts.append(getattr(item, "text", "") or "")
            elif kind == "reasoning":
                if getattr(item, "text", None):
                    items.append({"type": "reasoning", "content": item.text, "id": f"{message_id}-reasoning"})
            elif kind == "function_call":
                items.append({"type": "function_call", "call_id": item.id or f"{message_id}-call",
                              "name": item.name or "", "arguments": _arguments_text(item.arguments)})
            elif kind == "function_result":
                items.append({"type": "function_call_output", "call_id": item.id or f"{message_id}-call",
                              "output": _to_text(item.result)})
            elif role == "user" and kind in ("image", "file_reference", "binary", "audio"):
                texts.append(_media_ref(item))
        text = "\n".join(t for t in texts if t) if role == "user" else "".join(texts)
        if text.strip() and role in ("user", "assistant"):
            items.append({"type": "message", "role": role, "content": text, "id": message_id})
    return items


def _user_messages(messages: Any) -> list[Any]:
    """The turn's input as messages (SK accepts a str, a message, or a list)."""
    if messages is None:
        return []
    inputs = messages if isinstance(messages, list) else [messages]
    contents = _sdk("run", "semantic_kernel.contents")
    user = contents.utils.author_role.AuthorRole.USER
    return [contents.ChatMessageContent(role=user, content=m) if isinstance(m, str) else m for m in inputs]


class SemanticKernelAdapter(ItemsAdapterBase):
    """Semantic Kernel adapter — one instance per process, serving N users and sessions.

    Holds no credentials: ``run``, ``plugin``, ``push`` ... take the end
    user's ``auth=``. See :class:`ItemsAdapterBase` for constructor options.
    """

    framework_name = "SemanticKernel"

    def __init__(self, agent_id: str, **kwargs: Any) -> None:
        if importlib.util.find_spec(_SDK_MODULE) is None:
            warnings.warn(
                "semantic_kernel is not installed. SemanticKernelAdapter.run() / plugin() "
                f"will fail until you install it:\n\n    {_SDK_INSTALL_HINT}\n",
                stacklevel=2,
            )
        super().__init__(agent_id, **kwargs)

    # ─── One-call wiring ──────────────────────────────────────────

    async def run(
        self,
        agent: Any,
        messages: Any,
        *,
        session_id: str,
        owner_id: str | None = None,
        auth: PerCallAuth | None = None,
        thread: Any = None,
        on_intermediate_message: Any = None,
        **invoke_kwargs: Any,
    ) -> Any:
        """Invoke the agent for one turn and post it. Returns the last
        ``AgentResponseItem`` (``.message``, ``.thread``).

        ``invoke_kwargs`` pass through to ``agent.invoke``; your
        ``on_intermediate_message`` still sees every message.
        """
        wired = await self.wrap_agent(agent, session_id, owner_id, auth=auth)
        turn: list[Any] = [*_user_messages(messages)]

        async def collect(message: Any) -> None:
            turn.append(message)
            if on_intermediate_message is not None:
                await on_intermediate_message(message)

        last = None
        async for item in wired.invoke(messages, thread=thread, on_intermediate_message=collect, **invoke_kwargs):
            last = item
            turn.append(item.message)
        turn_id = uuid.uuid4().hex
        await self.push_items(session_id, items_from_messages(turn, id_prefix=turn_id),
                              owner_id=owner_id, interaction_id=turn_id, auth=auth)
        return last

    async def wrap_agent(
        self,
        agent: Any,
        session_id: str,
        owner_id: str | None = None,
        *,
        auth: PerCallAuth | None = None,
        formatter: ContextFormatter | None = None,
    ) -> Any:
        """A copy of ``agent`` whose kernel (a clone) has the plugin and whose
        instructions carry the context. The original agent and kernel are unchanged."""
        user = self.check_auth(auth)
        kernel = agent.kernel.clone()
        kernel.add_plugin(self.plugin(session_id, owner_id, auth=user))
        update: dict[str, Any] = {"kernel": kernel}
        seeded = await self.seeded_context(session_id, owner_id, user, formatter)
        if seeded:
            base = agent.instructions or ""
            update["instructions"] = f"{base}\n\n{_escape_template(seeded)}" if base else _escape_template(seeded)
        return agent.model_copy(update=update)

    # ─── Primitives ───────────────────────────────────────────────

    def plugin(
        self,
        session_id: str,
        owner_id: str | None = None,
        *,
        auth: PerCallAuth | None = None,
        name: str = PLUGIN_NAME,
    ) -> Any:
        """A ``KernelPlugin`` with ``recall_customer_context``, bound to one
        conversation and user so the model never supplies a customer id."""
        functions = _sdk("plugin", "semantic_kernel.functions")
        user = self.check_auth(auth)
        adapter = self

        @functions.kernel_function(name=RECALL_TOOL_NAME, description=RECALL_TOOL_DESCRIPTION)
        async def recall(topic: Annotated[str, RECALL_TOPIC_DESCRIPTION] = "") -> str:
            return await adapter.recall(session_id, owner_id, user, topic)

        return functions.KernelPlugin.from_object(name, {RECALL_TOOL_NAME: recall})

    # ─── Ingestion ────────────────────────────────────────────────

    def snapshot(
        self,
        session_id: str,
        history: Any = None,
        *,
        owner_id: str | None = None,
        start: int = 0,
    ) -> list[Record]:
        """Records for ``history.messages[start:]``. Pure."""
        messages = self._messages(history, start)
        return self.snapshot_items(session_id, items_from_messages(messages, id_prefix=session_id, offset=start),
                                   owner_id=owner_id)

    async def push_chat_history(
        self,
        session_id: str,
        history: Any,
        *,
        start: int = 0,
        owner_id: str | None = None,
        auth: PerCallAuth | None = None,
    ) -> None:
        """Post ``history.messages[start:]`` (a ``ChatHistory``, its
        ``serialize()`` JSON, or a message list)."""
        messages = self._messages(history, start)
        await self.push_items(session_id, items_from_messages(messages, id_prefix=session_id, offset=start),
                              owner_id=owner_id, interaction_id=uuid.uuid4().hex, auth=auth)

    push = push_chat_history

    @staticmethod
    def _messages(history: Any, start: int) -> list[Any]:
        if history is None:
            return []
        if isinstance(history, (str, bytes)):
            contents = _sdk("push_chat_history", "semantic_kernel.contents")
            history = contents.ChatHistory.restore_chat_history(
                history if isinstance(history, str) else history.decode())
        return list(getattr(history, "messages", history))[start:]


__all__ = ["PLUGIN_NAME", "SemanticKernelAdapter", "items_from_messages"]
