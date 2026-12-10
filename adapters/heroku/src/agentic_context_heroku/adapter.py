# Copyright (c) 2026, Salesforce, Inc.,
# All rights reserved.
# For full license text, see the LICENSE.txt file

"""Heroku Managed Inference and Agents adapter for agent-context-sdk.

Two ways to run a turn, both posting it to Agent Memory:

* ``run()`` calls ``/v1/agents/heroku``: Heroku runs the agent loop and its
  tools (``heroku_tool`` and ``mcp``) on your dynos and streams each model
  and tool step back. The conversation's context goes in the system message.
* ``chat()`` calls ``/v1/chat/completions`` with your function tools and the
  ``recall_customer_context`` tool; the adapter runs the tool loop in your
  process.

::

    adapter = HerokuAdapter("support-bot")   # INFERENCE_URL / _KEY / _MODEL_ID
    auth = ContextAuth(..., aid="support-bot", xid=end_user_id)
    turn = await adapter.run(
        [{"role": "user", "content": "Why did my last deploy fail?"}],
        session_id="conv-123", auth=auth,
        tools=[{"type": "heroku_tool", "name": "dyno_run_command",
                "runtime_params": {"target_app_name": "my-app", "tool_params": {...}}}],
    )
    print(turn.text)
    ...
    await adapter.release(auth)   # when this user is done
    await adapter.close()         # at app shutdown

The inference key is your app's model credential (as a boto3 client is for
Bedrock). Agent Memory calls take the end user's ``auth=``; the adapter
holds no end-user credentials.
"""
from __future__ import annotations

import inspect
import json
import logging
import os
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
from agentic_context import Record
from agentic_context._connections import PerCallAuth
from agentic_context_openai.items_adapter import (
    RECALL_TOOL_DESCRIPTION,
    RECALL_TOOL_NAME,
    RECALL_TOPIC_DESCRIPTION,
    ContextFormatter,
    ItemsAdapterBase,
)

logger = logging.getLogger(__name__)

ToolHandler = Callable[[dict[str, Any]], Any]

RECALL_FUNCTION = {
    "type": "function",
    "function": {
        "name": RECALL_TOOL_NAME,
        "description": RECALL_TOOL_DESCRIPTION,
        "parameters": {
            "type": "object",
            "properties": {"topic": {"type": "string", "description": RECALL_TOPIC_DESCRIPTION}},
        },
    },
}


@dataclass
class HerokuTurn:
    """One turn: the final answer text and every completion the model and
    tools produced (``chat.completion`` / ``tool.completion`` objects)."""

    text: str
    session_id: str
    completions: list[dict[str, Any]] = field(default_factory=list)

    @property
    def messages(self) -> list[dict[str, Any]]:
        """The turn's new messages, ready to append to your history."""
        return [m for c in self.completions if (m := _message(c))]


def _message(completion: dict[str, Any]) -> dict[str, Any]:
    choices = completion.get("choices") or [{}]
    return dict(choices[0].get("message") or {})


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):  # content parts
        return "".join(p.get("text", "") for p in value if isinstance(p, dict))
    if value is None:
        return ""
    return json.dumps(value, default=str, ensure_ascii=False)


def new_user_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The turn's input: the user messages after the last assistant or tool
    message (earlier ones were posted on earlier turns)."""
    out: list[dict[str, Any]] = []
    for message in reversed(messages):
        if message.get("role") in ("assistant", "tool"):
            break
        if message.get("role") == "user":
            out.append(message)
    return list(reversed(out))


def items_from_completions(
    completions: Sequence[dict[str, Any]],
    *,
    turn_id: str,
    user_messages: Sequence[dict[str, Any]] = (),
    at: datetime | None = None,
) -> list[dict[str, Any]]:
    """Responses items for one turn: the user's messages, then each
    completion's reasoning, text, tool calls and tool results, in order."""
    at = at or datetime.now(timezone.utc)
    items: list[dict[str, Any]] = []

    def add(item: dict[str, Any]) -> None:
        n = len(items)
        items.append({**item, "id": item.get("id") or f"{turn_id}-{n}",
                      "timestamp": (at + timedelta(microseconds=n)).isoformat()})

    for message in user_messages:
        text = _text(message.get("content"))
        if text.strip():
            add({"type": "message", "role": "user", "content": text})
    for completion in completions:
        message = _message(completion)
        if message.get("role") == "tool" or completion.get("object") == "tool.completion":
            add({"type": "function_call_output", "call_id": message.get("tool_call_id") or "",
                 "output": _text(message.get("content"))})
            continue
        reasoning = message.get("reasoning") or {}
        if isinstance(reasoning, dict) and reasoning.get("thinking"):
            add({"type": "reasoning", "content": reasoning["thinking"]})
        text = _text(message.get("content"))
        if text.strip():
            add({"type": "message", "role": "assistant", "content": text})
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            arguments = fn.get("arguments")
            add({"type": "function_call", "call_id": call.get("id") or "", "name": fn.get("name") or "",
                 "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments or {})})
    return items


def _with_context(messages: Sequence[dict[str, Any]], context: str) -> list[dict[str, Any]]:
    out = [dict(m) for m in messages]
    if not context:
        return out
    if out and out[0].get("role") == "system":
        out[0]["content"] = f"{_text(out[0].get('content'))}\n\n{context}".strip()
    else:
        out.insert(0, {"role": "system", "content": context})
    return out


async def _sse(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    """``event: message`` payloads until ``[DONE]`` (spacing-tolerant)."""
    event, data = "message", list[str]()
    async for line in response.aiter_lines():
        if not line.strip():
            if data:
                payload = "\n".join(data)
                data = []
                if payload.strip() == "[DONE]" or event == "done":
                    return
                if event == "message":
                    yield json.loads(payload)
            event = "message"
            continue
        name, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if name == "event":
            event = value.strip()
        elif name == "data":
            data.append(value)
    if data and "\n".join(data).strip() != "[DONE]" and event == "message":
        yield json.loads("\n".join(data))


class HerokuAdapter(ItemsAdapterBase):
    """Heroku Managed Inference and Agents adapter — one instance per model
    resource, serving N users and sessions.

    Args:
        agent_id: The Agent Memory registered agent id.
        inference_url / inference_key / model: Default to the add-on's
            ``INFERENCE_URL`` and ``INFERENCE_KEY``, and to
            ``INFERENCE_MODEL_ID`` (set it to the attached model).
        client: An ``httpx.AsyncClient`` (the adapter makes one if omitted
            and closes only its own).

    See :class:`ItemsAdapterBase` for ``dataspace``, ``context_mode`` ...
    """

    framework_name = "Heroku"

    def __init__(
        self,
        agent_id: str,
        *,
        inference_url: str | None = None,
        inference_key: str | None = None,
        model: str | None = None,
        client: httpx.AsyncClient | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(agent_id, **kwargs)
        self.inference_url = (inference_url or os.environ.get("INFERENCE_URL", "")).rstrip("/")
        self._key = inference_key or os.environ.get("INFERENCE_KEY", "")
        self.model = model or os.environ.get("INFERENCE_MODEL_ID", "")
        self._client = client
        self._own_client = client is None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(120, connect=10))
        return self._client

    def _request(self, body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        if not self.inference_url or not self._key:
            raise ValueError("HerokuAdapter needs INFERENCE_URL and INFERENCE_KEY (or inference_url= / inference_key=)")
        body = {"model": self.model, **body}
        if not body.get("model"):
            raise ValueError("HerokuAdapter needs a model (INFERENCE_MODEL_ID or model=)")
        return body, {"Authorization": f"Bearer {self._key}"}

    # ─── /v1/agents/heroku ────────────────────────────────────────

    async def run(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        session_id: str,
        auth: PerCallAuth | None = None,
        owner_id: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        formatter: ContextFormatter | None = None,
        **body: Any,
    ) -> HerokuTurn:
        """Run one turn on ``/v1/agents/heroku`` and post it (best-effort).
        ``messages`` is the chat so far, ending with the user's message;
        ``body`` passes through (``max_tokens_per_inference_request``, ...)."""
        user = self.check_auth(auth)
        context = await self.seeded_context(session_id, owner_id, user, formatter)
        request, headers = self._request({"messages": _with_context(messages, context), **body})
        if tools:
            request["tools"] = tools
        completions: list[dict[str, Any]] = []
        try:
            async with self.client.stream("POST", f"{self.inference_url}/v1/agents/heroku",
                                          json=request, headers=headers) as response:
                if response.status_code >= 300:
                    await response.aread()
                    raise RuntimeError(f"Heroku agents call failed with HTTP {response.status_code}")
                async for completion in _sse(response):
                    completions.append(completion)
        finally:
            await self._post(session_id, messages, completions, owner_id, user)
        return HerokuTurn(text=self._answer(completions), session_id=session_id, completions=completions)

    # ─── /v1/chat/completions ─────────────────────────────────────

    async def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        session_id: str,
        auth: PerCallAuth | None = None,
        owner_id: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_handlers: dict[str, ToolHandler] | None = None,
        recall_tool: bool = True,
        max_round_trips: int = 5,
        formatter: ContextFormatter | None = None,
        **body: Any,
    ) -> HerokuTurn:
        """Run one turn on ``/v1/chat/completions`` with a local tool loop,
        then post it (best-effort). ``tool_handlers`` maps each of your
        function tools to ``fn(arguments) -> result`` (sync or async);
        ``recall_customer_context`` is answered for you."""
        user = self.check_auth(auth)
        context = await self.seeded_context(session_id, owner_id, user, formatter)
        handlers = dict(tool_handlers or {})
        all_tools = list(tools or [])
        if recall_tool:
            all_tools.append(RECALL_FUNCTION)
        history = _with_context(messages, context)
        completions: list[dict[str, Any]] = []
        try:
            for _ in range(max(1, max_round_trips)):
                request, headers = self._request({"messages": history, **body})
                if all_tools:
                    request["tools"] = all_tools
                    # Heroku defaults tool_choice to "required"; that would never end the loop.
                    request.setdefault("tool_choice", "auto")
                response = await self.client.post(f"{self.inference_url}/v1/chat/completions",
                                                  json=request, headers=headers)
                if response.status_code >= 300:
                    raise RuntimeError(f"Heroku chat call failed with HTTP {response.status_code}")
                completion = response.json()
                completions.append(completion)
                message = _message(completion)
                calls = message.get("tool_calls") or []
                if not calls:
                    break
                history.append({k: v for k, v in message.items() if k in ("role", "content", "tool_calls")})
                for call in calls:
                    output = await self._call_tool(call, handlers, session_id, owner_id, user)
                    result = {"role": "tool", "tool_call_id": call.get("id"), "content": output}
                    history.append(result)
                    completions.append({"object": "tool.completion", "choices": [{"message": {
                        **result, "name": (call.get("function") or {}).get("name")}}]})
        finally:
            await self._post(session_id, messages, completions, owner_id, user)
        return HerokuTurn(text=self._answer(completions), session_id=session_id, completions=completions)

    async def _call_tool(self, call: dict[str, Any], handlers: dict[str, ToolHandler],
                         session_id: str, owner_id: str | None, auth: PerCallAuth) -> str:
        fn = call.get("function") or {}
        name = fn.get("name") or ""
        try:
            arguments = json.loads(fn.get("arguments") or "{}") if isinstance(fn.get("arguments"), str) \
                else dict(fn.get("arguments") or {})
        except ValueError:
            return json.dumps({"status": "error", "message": "arguments are not JSON"})
        if name == RECALL_TOOL_NAME:
            return await self.recall(session_id, owner_id, auth, str(arguments.get("topic") or ""))
        handler = handlers.get(name)
        if handler is None:
            return json.dumps({"status": "unknown_tool", "name": name})
        try:
            result = handler(arguments)
            if inspect.isawaitable(result):
                result = await result
        except Exception as exc:  # the model sees the failure, the turn goes on
            logger.warning("[Heroku] tool %s failed: %s", name, exc)
            return json.dumps({"status": "error", "message": str(exc)})
        return _text(result)

    # ─── Ingestion ────────────────────────────────────────────────

    @staticmethod
    def _answer(completions: Sequence[dict[str, Any]]) -> str:
        for completion in reversed(completions):
            message = _message(completion)
            if message.get("role") != "tool" and completion.get("object") != "tool.completion":
                return _text(message.get("content"))
        return ""

    async def _post(self, session_id: str, messages: Sequence[dict[str, Any]],
                    completions: list[dict[str, Any]], owner_id: str | None, auth: PerCallAuth) -> None:
        try:
            await self.push_completions(session_id, messages, completions, owner_id=owner_id, auth=auth)
        except Exception:  # posting is best-effort: never fail the turn
            logger.warning("[Heroku] ingest failed [session=%s]", session_id[:8], exc_info=True)

    def snapshot(
        self,
        session_id: str,
        messages: Sequence[dict[str, Any]] = (),
        completions: Sequence[dict[str, Any]] = (),
        *,
        owner_id: str | None = None,
        turn_id: str | None = None,
    ) -> list[Record]:
        """Records for one turn: its input ``messages`` and the
        ``completions`` returned. Pure."""
        turn_id = turn_id or uuid.uuid4().hex
        items = items_from_completions(completions, turn_id=turn_id, user_messages=new_user_messages(messages))
        return self.snapshot_items(session_id, items, owner_id=owner_id, interaction_id=turn_id)

    async def push_completions(
        self,
        session_id: str,
        messages: Sequence[dict[str, Any]],
        completions: Sequence[dict[str, Any]],
        *,
        owner_id: str | None = None,
        turn_id: str | None = None,
        auth: PerCallAuth | None = None,
    ) -> None:
        """Post one turn you ran yourself: the input ``messages`` (only the
        new user messages are posted) and the completions returned."""
        turn_id = turn_id or uuid.uuid4().hex
        items = items_from_completions(completions, turn_id=turn_id, user_messages=new_user_messages(messages))
        await self.push_items(session_id, items, owner_id=owner_id, interaction_id=turn_id, auth=auth)

    push = push_completions

    async def close(self) -> None:
        try:
            await super().close()
        finally:
            if self._own_client and self._client is not None:
                await self._client.aclose()
                self._client = None
